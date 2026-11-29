"""复刻求解器后端（FemBackend/FemOrAbaqus）——2D quad 族的零 license 快路径。

与 :mod:`cae_gym.law` 同一套协议与同一套诚实性约束：

    deck.inp（CPS4 2D 板）→ 解析/校验（纯 stdlib）→ solve_fn(deck) → 场
      → 合成 .dat/.sta（与 Abaqus 同格式）→ R2 原样裁决

**依赖边界（本模块零第三方依赖）**：真正的 FEM 求解需要 numpy 与一个外部 FEM 核，
它们住在仓外——本模块只定义编排（解析/合成/provenance/回退），求解经
``solve_fn`` 注入（签名见 :class:`FemBackend`）。未注入时 solve 抛
:class:`FemUnsupported`，`FemOrAbaqus` 自动回退真求解——安全默认。

适用域（2026-11-06 对拍实证）：CPS4（全积分平面应力
quad）2D 网格——外部 QUAD4 膜核与之**同网格同单元数学 = 精确复刻**
（对拍 0.000%）。CPS4R 是减缩积分语义不同；CPS3/3D/转角 dof/非齐次强制位移
一律 :class:`FemUnsupported`（回退真求解，不冒充）。

诚实性：`produces_odb=False`；合成 `.dat` 首行 `NOT ABAQUS` 横幅；workdir 落
`gym.fem.json`（backend/family/deck_sha256/solve_fn）。**R2 通过 ≠ Abaqus 通过**。
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

_FIELDS = ("U1", "U2", "U3", "UR1", "UR2", "UR3")
_SUPPORTED = {"CPS4"}       # 全积分平面应力 quad；CPS4R/CPS3/3D 语义不同 → 回退


class FemUnsupported(RuntimeError):
    """deck 超出复刻求解器适用域 → 调用方回退真求解。"""


# ---------------------------------------------------------------------------
# deck → FemCase（纯 stdlib 解析）
# ---------------------------------------------------------------------------

@dataclass
class FemCase:
    """解析后的 2D quad 板：几何/材料/BC/载荷（求解注入接口的载荷对象）。"""

    elem: str
    thickness: float
    E: float
    nu: float
    nodes: dict[int, tuple[float, float, float]]
    elements: dict[int, tuple[str, list[int]]]
    bc_nodes: dict[int, set[int]]            # nid -> {component 0/1}
    cloads: dict[int, float]                 # nid -> F_x（dof1）
    cloads_y: dict[int, float]               # nid -> F_y（dof2）
    n_nodes: int
    n_elems: int
    family: str = "plate-2d-quad"


def parse_fem_case(deck_text: str) -> FemCase:
    """deck 文本 → :class:`FemCase`。域外即抛 :class:`FemUnsupported`。"""
    from cae_reward import parse_inp

    ir = parse_inp(text=deck_text)
    geo = _parse_connectivity(deck_text)

    if not ir.loads or not ir.materials:
        raise FemUnsupported("deck 缺 CLOAD 或材料")
    if not ir.boundaries:
        raise FemUnsupported("BC 缺失：刚体模式未约束（删除边界的奖励攻击面）")
    if ir.materials[0].elastic is None:
        raise FemUnsupported("材料缺 *ELASTIC")
    E, nu = ir.materials[0].elastic

    elem_types = {t.upper() for t in ir.element_types}
    if not elem_types <= _SUPPORTED:
        raise FemUnsupported(f"单元类型超出适用域 {_SUPPORTED}: {sorted(elem_types)}")
    if any(abs(z) > 1e-9 for (_x, _y, z) in ir.nodes.values()):
        raise FemUnsupported("非 2D（节点 z≠0）")

    thickness = _section_thickness(deck_text)

    bc_nodes: dict[int, set[int]] = {}
    for b in ir.boundaries:
        if b.preset:
            raise FemUnsupported(f"BC preset 不支持: {b.preset}")
        if b.magnitude not in (None, 0):
            raise FemUnsupported(f"非零强制位移: {b.magnitude}")
        members = _members(b.target_raw, ir.nsets, ir.nodes)
        for d in b.dofs:
            if d not in (1, 2):
                raise FemUnsupported(f"BC dof 超出平面: {d}")
            for n in members:
                bc_nodes.setdefault(n, set()).add(d - 1)

    cloads: dict[int, float] = {}
    cloads_y: dict[int, float] = {}
    for load in ir.loads:
        if load.kind != "cload":
            raise FemUnsupported(f"载荷类型不支持: {load.kind}")
        members = _members(load.target_raw, ir.nsets, ir.nodes)
        for d, m in load.dof_mags:
            if d not in (1, 2):
                raise FemUnsupported(f"CLOAD dof 超出平面: {d}")
            tgt = cloads if d == 1 else cloads_y
            for n in members:
                tgt[n] = tgt.get(n, 0.0) + float(m)

    return FemCase(elem=sorted(elem_types)[0], thickness=thickness, E=E, nu=nu,
                   nodes=geo["nodes"], elements=geo["elements"],
                   bc_nodes=bc_nodes, cloads=cloads, cloads_y=cloads_y,
                   n_nodes=len(ir.nodes), n_elems=geo["n_elems"])


def _members(target: str, nsets: dict, nodes: dict) -> list[int]:
    if target in nsets:
        return sorted(nsets[target])
    try:
        n = int(target)
    except ValueError:
        raise FemUnsupported(f"BC/载荷目标是未知集合: {target}") from None
    if n not in nodes:
        raise FemUnsupported(f"节点 {n} 不在 *NODE 里")
    return [n]


def _section_thickness(deck_text: str) -> float:
    m = re.search(r"\*SOLID SECTION[^\n]*\n\s*([-+0-9.EeDd]+)\s*,?",
                  deck_text, re.IGNORECASE)
    if not m:
        raise FemUnsupported("缺 *SOLID SECTION 厚度行")
    return float(m.group(1).replace("D", "E"))


def _parse_connectivity(deck_text: str) -> dict:
    """*NODE/*ELEMENT 连接表（cae_reward.parse_inp 不含连接，此为 stdlib 补）。"""
    lines = deck_text.splitlines()
    nodes: dict[int, tuple[float, float, float]] = {}
    elements: dict[int, tuple[str, list[int]]] = {}
    cur = None
    node_re = re.compile(r"^\s*(\d+)\s*,\s*([-+0-9.EeDd]+)\s*,\s*([-+0-9.EeDd]+)"
                         r"(?:\s*,\s*([-+0-9.EeDd]+))?\s*$")
    for raw in lines:
        line = raw.split("**")[0].rstrip()
        if not line.strip():
            cur = None
            continue
        if line.lstrip().upper().startswith("*"):
            up = line.lstrip().upper()
            if up.startswith("*NODE") and "OUTPUT" not in up and not up.startswith("*NSET"):
                cur = "node"
            elif up.startswith("*ELEMENT"):
                m = re.search(r"TYPE\s*=\s*([A-Z0-9]+)", up)
                cur = ("elem", m.group(1) if m else "UNKNOWN")
            else:
                cur = None
            continue
        if cur == "node":
            m = node_re.match(line)
            if m:
                z = float(m.group(4).replace("D", "E")) if m.group(4) else 0.0
                nodes[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), z)
        elif isinstance(cur, tuple) and cur[0] == "elem":
            parts = [int(p.strip()) for p in line.split(",") if p.strip()]
            elements[parts[0]] = (cur[1], parts[1:])
    return {"nodes": nodes, "elements": elements, "n_elems": len(elements)}


# ---------------------------------------------------------------------------
# .dat / .sta 合成（与 Abaqus/r2 解析器同格式）
# ---------------------------------------------------------------------------

def _dat_text(case: FemCase, u: dict[int, tuple[float, float]]) -> str:
    head = [
        "** SOLVED BY FEM REPLICA (cae_gym/fem solve_fn) - NOT ABAQUS **",
        "** 仅供奖励链快速求值；审计请以 gym.fem.json 的 backend 字段为准 **",
        "",
        "                                       N O D E   O U T P U T",
        "",
        "       NODE FOOT-  " + "  ".join(f"{f:<15s}" for f in _FIELDS),
        "            NOTE",
        "",
    ]
    rows = [f"{n:10d}" + "".join(f"  {v:15.7E}" for v in
                                 (u[n][0], u[n][1], 0.0, 0.0, 0.0, 0.0))
            for n in sorted(case.nodes)]
    return "\n".join(head + rows) + "\n"


_STA_TEXT = ("                                    S T A   R T\n\n"
             "  ANALYSIS SUMMARY\n\n"
             "  THE ANALYSIS HAS COMPLETED SUCCESSFULLY\n")


# ---------------------------------------------------------------------------
# SolverBackend 实现
# ---------------------------------------------------------------------------

class FemBackend:
    """`SolverBackend` 的复刻求解器实现（零 license）。

    ``solve_fn``：注入的求解可调用，签名
    ``solve_fn(case: FemCase) -> dict[nid, (ux, uy)]``（位移单位与 deck 一致）。
    numpy 与 FEM 核的适配器住在仓外（本仓零第三方依赖）；未注入时 solve 抛
    :class:`FemUnsupported` → `FemOrAbaqus` 回退真求解。
    """

    name = "fem"
    produces_odb = False       # 只产 gym.fem.json，绝不伪造 .odb

    def __init__(self, solve_fn=None) -> None:
        self._solve_fn = solve_fn

    def datacheck(self, deck_path: Path, workdir: Path):
        from cae_reward import verdict_from_stdout
        try:
            parse_fem_case(Path(deck_path).read_text())
        except FemUnsupported as exc:
            return verdict_from_stdout(f"Abaqus Error: ***ERROR: {exc}")
        return verdict_from_stdout("Abaqus JOB gym COMPLETED")

    def solve(self, deck_path: Path, workdir: Path):
        deck_text = Path(deck_path).read_text()
        case = parse_fem_case(deck_text)
        if self._solve_fn is None:
            raise FemUnsupported("solve_fn 未注入——FEM 适配器在仓外"
                                 "（见模块 docstring 依赖边界）")
        workdir = Path(workdir)
        t0 = time.perf_counter()
        u = self._solve_fn(case)
        wall = time.perf_counter() - t0

        dat, sta = workdir / "gym.dat", workdir / "gym.sta"
        dat.write_text(_dat_text(case, u))
        sta.write_text(_STA_TEXT)
        (workdir / "gym.fem.json").write_text(json.dumps({
            "backend": "fem",
            "family": case.family,
            "elem": case.elem,
            "n_nodes": case.n_nodes,
            "n_elems": case.n_elems,
            "deck_sha256": hashlib.sha256(deck_text.encode()).hexdigest(),
            "solve_fn": getattr(self._solve_fn, "__name__", repr(self._solve_fn)),
            "wall_s": round(wall, 4),
            "note": "gym.dat is NOT an Abaqus result",
        }, indent=1, ensure_ascii=False) + "\n")
        return sta.read_text(), dat.read_text(), workdir / "gym.odb"


class FemOrAbaqus:
    """复刻求解器 + 回退：适用域内走 fem（零 license），域外交给真求解。

    `last_backend` 记录本次走的哪条路，调用方应写进 episode 元数据——
    **R2 通过 ≠ Abaqus 通过**。
    """

    name = "fem|abaqus"

    @property
    def produces_odb(self) -> bool:
        """走到 fem 分支时没有 .odb；回退 Abaqus 时才有。"""
        return self.last_backend != "fem"

    def __init__(self, abaqus=None, fem: FemBackend | None = None) -> None:
        self._fem = fem or FemBackend()
        self._abq = abaqus      # None = 首次回退时才建，届时才要求 ABAQUS_CMD
        self.last_backend: str | None = None

    def _abaqus(self):
        if self._abq is None:
            from .env import AbaqusBackend
            self._abq = AbaqusBackend()
        return self._abq

    def datacheck(self, deck_path: Path, workdir: Path):
        verdict = self._fem.datacheck(deck_path, workdir)
        if getattr(verdict, "passed", False):
            self.last_backend = "fem"
            return verdict
        abq = self._abaqus()      # 先构造回退目标：构造失败时 last_backend 不该写成 "abaqus"
        self.last_backend = "abaqus"
        return abq.datacheck(deck_path, workdir)

    def solve(self, deck_path: Path, workdir: Path):
        try:
            out = self._fem.solve(deck_path, workdir)
        except FemUnsupported:
            abq = self._abaqus()  # 同上
            self.last_backend = "abaqus"
            return abq.solve(deck_path, workdir)
        self.last_backend = "fem"
        return out

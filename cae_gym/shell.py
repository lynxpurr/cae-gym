"""复刻求解器后端（ShellBackend/ShellOrAbaqus）——线性 S4R 壳族的零 license 快路径。

与 :mod:`cae_gym.fem` 同一套协议与同一套诚实性约束（三层快路径扩为四层：
Law → Fem(2D) → **Shell(3D S4R)** → Abaqus 回退）：

    deck.inp（S4R 壳）→ 解析/校验（纯 stdlib）→ solve_fn(deck) → 6-dof 场
      → 合成 .dat/.sta（与 Abaqus 同格式）→ R2 原样裁决

**依赖边界（本模块零第三方依赖）**：真正的壳求解需要 numpy/scipy 与一个外部壳核
（元级核、mesh 级组装与系统级对拍均在仓外完成），它们住在仓外——本模块只定义编排（解析/合成/provenance/回退），
求解经 ``solve_fn`` 注入（签名见 :class:`ShellBackend`）。未注入时 solve 抛
:class:`ShellUnsupported`，`ShellOrAbaqus` 自动回退真求解——安全默认。

适用域（2026-11-11 对拍实证）：**S4R 线性静力壳**
——同网格 6-dof 全场对拍 11/11 ≤0.95%（门 2.5%）。S4/其它单元/几何非线性/
*DSLOAD 一律 :class:`ShellUnsupported`（回退真求解，不冒充）。转动 dof：
BC 与 CLOAD 的 dof 4–6（UR 分量/力矩）**在域内**——这是壳与 2D fem 后端的
本质差别；*BOUNDARY 的 preset 与非零强制位移仍拒。

诚实性：`produces_odb=False`；合成 `.dat` 首行 `NOT ABAQUS` 横幅；workdir 落
`gym.shell.json`（backend/family/deck_sha256/solve_fn）。**R2 通过 ≠ Abaqus 通过**。
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .fem import _members, _parse_connectivity

_FIELDS = ("U1", "U2", "U3", "UR1", "UR2", "UR3")
_SUPPORTED = {"S4R"}        # 线性减缩积分壳；S4/其它/非线性 → 回退


class ShellUnsupported(RuntimeError):
    """deck 超出复刻求解器适用域 → 调用方回退真求解。"""


# ---------------------------------------------------------------------------
# deck → ShellCase（纯 stdlib 解析）
# ---------------------------------------------------------------------------

@dataclass
class ShellCase:
    """解析后的 S4R 壳：几何/材料/BC/载荷（求解注入接口的载荷对象）。

    bc_nodes 的 dof 与 cloads 的分量均为 **0-based 0..5**（U1..U3, UR1..UR3）；
    cloads 的后三分量是绕全局轴的力矩。
    """

    elem: str
    thickness: float
    E: float
    nu: float
    nodes: dict[int, tuple[float, float, float]]
    elements: dict[int, tuple[str, list[int]]]
    bc_nodes: dict[int, set[int]]                     # nid -> {component 0..5}
    cloads: dict[int, tuple[float, float, float, float, float, float]]
    n_nodes: int
    n_elems: int
    family: str = "shell-s4r"


def parse_shell_case(deck_text: str) -> ShellCase:
    """deck 文本 → :class:`ShellCase`。域外即抛 :class:`ShellUnsupported`。"""
    from cae_reward import parse_inp

    ir = parse_inp(text=deck_text)
    geo = _parse_connectivity(deck_text)

    if not ir.loads or not ir.materials:
        raise ShellUnsupported("deck 缺 CLOAD 或材料")
    if not ir.boundaries:
        raise ShellUnsupported("BC 缺失：刚体模式未约束（删除边界的奖励攻击面）")
    if ir.materials[0].elastic is None:
        raise ShellUnsupported("材料缺 *ELASTIC")
    E, nu = ir.materials[0].elastic

    elem_types = {t.upper() for t in ir.element_types}
    if not elem_types <= _SUPPORTED:
        raise ShellUnsupported(f"单元类型超出适用域 {_SUPPORTED}: {sorted(elem_types)}")

    thickness = _shell_section_thickness(deck_text)

    bc_nodes: dict[int, set[int]] = {}
    for b in ir.boundaries:
        if b.preset:
            raise ShellUnsupported(f"BC preset 不支持: {b.preset}")
        if b.magnitude not in (None, 0):
            raise ShellUnsupported(f"非零强制位移: {b.magnitude}")
        members = _members(b.target_raw, ir.nsets, ir.nodes)
        for d in b.dofs:
            if d not in (1, 2, 3, 4, 5, 6):
                raise ShellUnsupported(f"BC dof 超出 6-dof: {d}")
            for n in members:
                bc_nodes.setdefault(n, set()).add(d - 1)

    cloads: dict[int, list[float]] = {}
    for load in ir.loads:
        if load.kind != "cload":
            raise ShellUnsupported(f"载荷类型不支持: {load.kind}")
        members = _members(load.target_raw, ir.nsets, ir.nodes)
        for d, m in load.dof_mags:
            if d not in (1, 2, 3, 4, 5, 6):
                raise ShellUnsupported(f"CLOAD dof 超出 6-dof: {d}")
            for n in members:
                vec = cloads.setdefault(n, [0.0] * 6)
                vec[d - 1] += float(m)

    return ShellCase(elem=sorted(elem_types)[0], thickness=thickness, E=E, nu=nu,
                     nodes=geo["nodes"], elements=geo["elements"],
                     bc_nodes=bc_nodes,
                     cloads={n: tuple(v) for n, v in cloads.items()},
                     n_nodes=len(ir.nodes), n_elems=geo["n_elems"])


def _shell_section_thickness(deck_text: str) -> float:
    m = re.search(r"\*SHELL SECTION[^\n]*\n\s*([-+0-9.EeDd]+)\s*,?",
                  deck_text, re.IGNORECASE)
    if not m:
        raise ShellUnsupported("缺 *SHELL SECTION 厚度行")
    return float(m.group(1).replace("D", "E"))


# ---------------------------------------------------------------------------
# .dat / .sta 合成（与 Abaqus/r2 解析器同格式；壳 = 6 分量表）
# ---------------------------------------------------------------------------

def _dat_text(case: ShellCase, u: dict[int, tuple[float, ...]]) -> str:
    head = [
        "** SOLVED BY S4R REPLICA (cae_gym/shell solve_fn) - NOT ABAQUS **",
        "** 仅供奖励链快速求值；审计请以 gym.shell.json 的 backend 字段为准 **",
        "",
        "                                       N O D E   O U T P U T",
        "",
        "       NODE FOOT-  " + "  ".join(f"{f:<15s}" for f in _FIELDS),
        "            NOTE",
        "",
    ]
    rows = [f"{n:10d}" + "".join(f"  {v:15.7E}" for v in
                                 (u[n][0], u[n][1], u[n][2], u[n][3], u[n][4], u[n][5]))
            for n in sorted(case.nodes)]
    return "\n".join(head + rows) + "\n"


_STA_TEXT = ("                                    S T A   R T\n\n"
             "  ANALYSIS SUMMARY\n\n"
             "  THE ANALYSIS HAS COMPLETED SUCCESSFULLY\n")


# ---------------------------------------------------------------------------
# SolverBackend 实现
# ---------------------------------------------------------------------------

class ShellBackend:
    """`SolverBackend` 的 S4R 壳复刻实现（零 license）。

    ``solve_fn``：注入的求解可调用，签名
    ``solve_fn(case: ShellCase) -> dict[nid, (u1,u2,u3,ur1,ur2,ur3)]``
    （位移单位与 deck 一致；转角 = 全局物理转角，Abaqus UR 口径）。
    numpy/scipy 与壳核的适配器住在仓外（本仓零第三方依赖）；未注入时
    solve 抛 :class:`ShellUnsupported` → `ShellOrAbaqus` 回退真求解。
    """

    name = "shell"
    produces_odb = False       # 只产 gym.shell.json，绝不伪造 .odb

    def __init__(self, solve_fn=None) -> None:
        self._solve_fn = solve_fn

    def datacheck(self, deck_path: Path, workdir: Path):
        from cae_reward import verdict_from_stdout
        try:
            parse_shell_case(Path(deck_path).read_text())
        except ShellUnsupported as exc:
            return verdict_from_stdout(f"Abaqus Error: ***ERROR: {exc}")
        return verdict_from_stdout("Abaqus JOB gym COMPLETED")

    def solve(self, deck_path: Path, workdir: Path):
        deck_text = Path(deck_path).read_text()
        case = parse_shell_case(deck_text)
        if self._solve_fn is None:
            raise ShellUnsupported("solve_fn 未注入——S4R 适配器在仓外"
                                   "（见模块 docstring 依赖边界）")
        workdir = Path(workdir)
        t0 = time.perf_counter()
        u = self._solve_fn(case)
        wall = time.perf_counter() - t0

        dat, sta = workdir / "gym.dat", workdir / "gym.sta"
        dat.write_text(_dat_text(case, u))
        sta.write_text(_STA_TEXT)
        (workdir / "gym.shell.json").write_text(json.dumps({
            "backend": "shell",
            "family": case.family,
            "elem": case.elem,
            "thickness": case.thickness,
            "n_nodes": case.n_nodes,
            "n_elems": case.n_elems,
            "deck_sha256": hashlib.sha256(deck_text.encode()).hexdigest(),
            "solve_fn": getattr(self._solve_fn, "__name__", repr(self._solve_fn)),
            "wall_s": round(wall, 4),
            "note": "gym.dat is NOT an Abaqus result",
        }, indent=1, ensure_ascii=False) + "\n")
        return sta.read_text(), dat.read_text(), workdir / "gym.odb"


class ShellOrAbaqus:
    """S4R 复刻 + 回退：适用域内走 shell（零 license），域外交给真求解。

    `last_backend` 记录本次走的哪条路，调用方应写进 episode 元数据——
    **R2 通过 ≠ Abaqus 通过**。
    """

    name = "shell|abaqus"

    @property
    def produces_odb(self) -> bool:
        """走到 shell 分支时没有 .odb；回退 Abaqus 时才有。"""
        return self.last_backend != "shell"

    def __init__(self, abaqus=None, shell: ShellBackend | None = None) -> None:
        self._shell = shell or ShellBackend()
        self._abq = abaqus      # None = 首次回退时才建，届时才要求 ABAQUS_CMD
        self.last_backend: str | None = None

    def _abaqus(self):
        if self._abq is None:
            from .env import AbaqusBackend
            self._abq = AbaqusBackend()
        return self._abq

    def datacheck(self, deck_path: Path, workdir: Path):
        verdict = self._shell.datacheck(deck_path, workdir)
        if getattr(verdict, "passed", False):
            self.last_backend = "shell"
            return verdict
        abq = self._abaqus()      # 先构造回退目标：构造失败时 last_backend 不该写成 "abaqus"
        self.last_backend = "abaqus"
        return abq.datacheck(deck_path, workdir)

    def solve(self, deck_path: Path, workdir: Path):
        try:
            out = self._shell.solve(deck_path, workdir)
        except ShellUnsupported:
            abq = self._abaqus()  # 同上
            self.last_backend = "abaqus"
            return abq.solve(deck_path, workdir)
        self.last_backend = "shell"
        return out

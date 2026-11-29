"""解析律求解后端（零 license、零第三方依赖，符合本仓 stdlib-only 约定）。

`cae_gym.env` 的 `SolverBackend` 是可注入协议（`datacheck` / `solve`），所以用
**闭式解**替换 Abaqus 不需要改奖励链逻辑：本模块把 deck 变成一个与 Abaqus 同格式
的 `.dat` / `.sta`，R2 裁决链原样复用。

适用族（线弹性静力、当前语料的全部 4 族）：
- B31 矩形截面悬臂 / 简支（Timoshenko：弯曲 + 剪切，A_s = A/1.2）
- B31 圆截面扭转（θ = TL/(GJ)，J = πd⁴/32）
- CPS4R 单向拉伸（含 Poisson 横缩）

精度（对照 92 个 Abaqus 真解，验证数据未随本仓分发）：
全场 relL2 **max 0.342%**；位移分量 ≤0.232%；UR1 精确；UR2 ≤0.933%；
**UR3 最差 6.35%**（Abaqus 用插值转角，粗网格差异最大 → 转角不作 oracle）。

⚠️ 诚实性约束：合成 `.dat` 首行写死 `** SOLVED BY ANALYTIC LAW ... NOT ABAQUS **`，
并在 workdir 落 `gym.law.json`（backend/family/deck_sha256）。**R2 通过 ≠ Abaqus 通过**，
判读报告必须带 `backend` 字段。

用法：
    from cae_gym import CaeEnv, LawOrAbaqus
    env = CaeEnv(..., solver=LawOrAbaqus())     # 能识别 → 律；否则自动回退 Abaqus
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

__all__ = ["LawBackend", "LawOrAbaqus", "LawUnsupported", "LawCase", "parse_law_case"]

_FIELDS = ("U1", "U2", "U3", "UR1", "UR2", "UR3")
_SHEAR_FACTOR_RECT = 1.2
_NODE_RE = re.compile(
    r"^\s*(\d+)\s*,\s*([-+0-9.EeDd]+)\s*,\s*([-+0-9.EeDd]+)"
    r"(?:\s*,\s*([-+0-9.EeDd]+))?\s*$")
_BANNER = ("** SOLVED BY ANALYTIC LAW (cae_gym.law) - NOT ABAQUS **")


class LawUnsupported(RuntimeError):
    """族无法识别 → 调用方应回退真求解。"""


@dataclass(frozen=True)
class LawCase:
    elem: str
    bc: str            # encastre | pinned
    dof: int
    P: float
    E: float
    nu: float
    L: float
    W: float
    b: float
    h: float
    x_load: float
    family: str


# ---------------------------------------------------------------------------
# deck 解析（几何 + 截面；载荷/材料/边界复用 cae_reward.parse_inp）
# ---------------------------------------------------------------------------

def _geometry(deck_text: str) -> dict:
    lines = deck_text.splitlines()
    nodes: dict[int, tuple[float, float, float]] = {}
    sec: tuple[float, ...] | None = None
    thickness = 1.0
    elem: str | None = None
    i = 0
    while i < len(lines):
        upper = lines[i].strip().upper()
        if upper.startswith("*NODE") and "OUTPUT" not in upper:
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("*"):
                m = _NODE_RE.match(lines[j])
                if m:
                    z = float(m.group(4).replace("D", "E")) if m.group(4) else 0.0
                    nodes[int(m.group(1))] = (float(m.group(2).replace("D", "E")),
                                              float(m.group(3).replace("D", "E")), z)
                j += 1
            i = j
            continue
        if upper.startswith("*ELEMENT"):
            m = re.search(r"TYPE\s*=\s*(\w+)", upper)
            if m:
                elem = m.group(1)
        elif upper.startswith("*BEAM SECTION"):
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            sec = tuple(float(t) for t in nxt.split(",") if t.strip())
            i += 2
            continue
        elif upper.startswith("*SOLID SECTION"):
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            try:
                thickness = float(nxt.split(",")[0])
            except ValueError:
                pass
            i += 2
            continue
        i += 1

    if not nodes:
        raise LawUnsupported("deck 无 *NODE")
    xs = [v[0] for v in nodes.values()]
    ys = [v[1] for v in nodes.values()]
    return {"nodes": nodes, "sec": sec, "thickness": thickness, "elem": elem,
            "L": max(xs) - min(xs), "W": max(ys) - min(ys)}


def parse_law_case(deck_text: str) -> LawCase:
    from cae_reward import parse_inp

    ir = parse_inp(text=deck_text)
    geom = _geometry(deck_text)
    if not ir.loads:
        raise LawUnsupported("deck 缺 *CLOAD")
    if not ir.materials or ir.materials[0].elastic is None:
        raise LawUnsupported("材料缺 *ELASTIC")

    E, nu = ir.materials[0].elastic
    dof_mags = ir.loads[0].dof_mags
    if not dof_mags:
        raise LawUnsupported("只支持 *CLOAD")
    dof = int(dof_mags[0][0])
    P = float(sum(m for _, m in dof_mags))
    for extra in ir.loads[1:]:                 # CPS4R 双载荷
        P += float(sum(m for _, m in extra.dof_mags))

    try:
        load_node = int(ir.loads[0].target_raw)
    except ValueError:
        raise LawUnsupported(f"载荷目标不是节点号: {ir.loads[0].target_raw}") from None
    nodes = geom["nodes"]
    if load_node not in nodes:
        raise LawUnsupported(f"载荷节点 {load_node} 不在 *NODE 内")
    x_load = nodes[load_node][0]

    bc = "encastre" if any((b.preset or "").upper() == "ENCASTRE"
                           for b in ir.boundaries) else "pinned"
    sec = geom["sec"]
    elem = geom["elem"] or next(iter(ir.element_types), "")

    if elem == "B31" and sec and len(sec) == 2:
        family = "cantilever_b31" if bc == "encastre" else "ssbeam_b31"
        b, h = sec[0], sec[1]
    elif elem == "B31" and sec and len(sec) == 1:
        if dof != 4:
            raise LawUnsupported(f"圆截面梁只支持扭转(dof=4)，实际 dof={dof}")
        family, b, h = "torsion_shaft_b31", sec[0], sec[0]   # 存半径
    elif elem in ("CPS4R", "CPS3", "CPE4R"):
        family, b, h = "tension_cps4r", geom["thickness"], geom["thickness"]
    else:
        raise LawUnsupported(f"无法识别族: elem={elem!r} sec={sec!r}")

    return LawCase(elem=elem, bc=bc, dof=dof, P=P, E=E, nu=nu, L=geom["L"],
                   W=geom["W"], b=b, h=h, x_load=x_load, family=family)


# ---------------------------------------------------------------------------
# 闭式解
# ---------------------------------------------------------------------------

def _node_fields(case: LawCase, coords: list[tuple[float, float]]) -> list[list[float]]:
    G = case.E / (2.0 * (1.0 + case.nu))
    out: list[list[float]] = []
    I = case.b * case.h ** 3 / 12.0
    As = case.b * case.h / _SHEAR_FACTOR_RECT

    for x, y in coords:
        u = [0.0] * 6
        if case.elem == "B31" and case.dof in (2, 3):
            if case.bc == "encastre":
                w = case.P * x * x * (3.0 * case.L - x) / (6.0 * case.E * I) \
                    + case.P * x / (G * As)
                dw = case.P * x * (2.0 * case.L - x) / (2.0 * case.E * I) \
                    + case.P / (G * As)
            else:
                a, L = case.x_load, case.L
                b = L - a
                if x <= a:
                    w = case.P * b * x * (L * L - b * b - x * x) / (6.0 * L * case.E * I) \
                        + case.P * b * x / (L * G * As)
                    dw = case.P * b * (L * L - b * b - 3.0 * x * x) / (6.0 * L * case.E * I) \
                        + case.P * b / (L * G * As)
                else:
                    w = case.P * a * (L - x) * (2.0 * L * x - x * x - a * a) \
                        / (6.0 * L * case.E * I) + case.P * a * (L - x) / (L * G * As)
                    dw = case.P * a * (2.0 * L * L - 6.0 * L * x + 3.0 * x * x + a * a) \
                        / (6.0 * L * case.E * I) - case.P * a / (L * G * As)
            u[case.dof - 1] = w
            if case.dof == 2:
                u[5] = dw          # UR3 = dw/dx
            else:
                u[4] = -dw         # UR2 = −dw/dx（面外）
        elif case.elem == "B31" and case.dof == 4:
            J = math.pi * (2.0 * case.h) ** 4 / 32.0
            u[3] = case.P * x / (G * J)
        elif case.elem in ("CPS4R", "CPS3", "CPE4R"):
            sigma = case.P / (max(case.W, 1e-12) * case.h)
            u[0] = sigma * x / case.E
            u[1] = -case.nu * sigma * y / case.E
        else:                                    # pragma: no cover
            raise LawUnsupported(f"无解析律: elem={case.elem} dof={case.dof}")
        out.append(u)
    return out


def _dat_text(deck_text: str, case: LawCase) -> str:
    geom = _geometry(deck_text)
    ids = sorted(geom["nodes"])
    coords = [(geom["nodes"][i][0], geom["nodes"][i][1]) for i in ids]
    fields_matrix = _node_fields(case, coords)

    lines = [
        _BANNER,
        "** 仅供奖励链快速求值；审计以 gym.law.json 的 backend 字段为准 **",
        "",
        "                                       N O D E   O U T P U T",
        "",
        "       NODE FOOT-  " + "  ".join(f"{f:<15s}" for f in _FIELDS),
        "            NOTE",
        "",
    ]
    for row_id, u in zip(ids, fields_matrix):
        lines.append(f"{row_id:10d}" + "".join(f"  {v:15.7E}" for v in u))
    return "\n".join(lines) + "\n"


_STA_TEXT = ("                                    S T A   R T\n\n"
             "  ANALYSIS SUMMARY\n\n"
             "  THE ANALYSIS HAS COMPLETED SUCCESSFULLY\n")


# ---------------------------------------------------------------------------
# SolverBackend 实现
# ---------------------------------------------------------------------------

class LawBackend:
    """`SolverBackend` 的闭式解实现（零 license、零依赖）。"""

    name = "law"
    produces_odb = False       # 只产 gym.law.json，绝不伪造 .odb

    def datacheck(self, deck_path: Path, workdir: Path):
        from cae_reward import verdict_from_stdout
        try:
            parse_law_case(Path(deck_path).read_text())
        except LawUnsupported as exc:
            return verdict_from_stdout(f"Abaqus Error: ***ERROR: {exc}")
        return verdict_from_stdout("Abaqus JOB gym COMPLETED")

    def solve(self, deck_path: Path, workdir: Path):
        deck_text = Path(deck_path).read_text()
        case = parse_law_case(deck_text)
        workdir = Path(workdir)
        dat, sta = workdir / "gym.dat", workdir / "gym.sta"
        dat.write_text(_dat_text(deck_text, case))
        sta.write_text(_STA_TEXT)
        (workdir / "gym.law.json").write_text(json.dumps({
            "backend": "law",
            "family": case.family,
            "deck_sha256": hashlib.sha256(deck_text.encode()).hexdigest(),
            "note": "gym.dat is NOT an Abaqus result",
        }, indent=1, ensure_ascii=False) + "\n")
        return sta.read_text(), dat.read_text(), workdir / "gym.odb"


class LawOrAbaqus:
    """快路径 + 回退：族可识别走律，否则交给真求解。

    `last_backend` 记录本次走的哪条路，调用方应写进 episode 元数据——
    **R2 通过 ≠ Abaqus 通过**。
    """

    name = "law|abaqus"

    @property
    def produces_odb(self) -> bool:
        """走到 law 分支时没有 .odb；回退 Abaqus 时才有。"""
        return self.last_backend != "law"

    def __init__(self, abaqus=None, law: LawBackend | None = None) -> None:
        self._law = law or LawBackend()
        self._abq = abaqus      # None = 首次回退时才建，届时才要求 ABAQUS_CMD
        self.last_backend: str | None = None

    def _abaqus(self):
        if self._abq is None:
            from .env import AbaqusBackend
            self._abq = AbaqusBackend()
        return self._abq

    def datacheck(self, deck_path: Path, workdir: Path):
        verdict = self._law.datacheck(deck_path, workdir)
        if getattr(verdict, "passed", False):
            self.last_backend = "law"
            return verdict
        abq = self._abaqus()      # 先构造回退目标：构造失败时 last_backend 不该写成 "abaqus"
        self.last_backend = "abaqus"
        return abq.datacheck(deck_path, workdir)

    def solve(self, deck_path: Path, workdir: Path):
        try:
            out = self._law.solve(deck_path, workdir)
        except LawUnsupported:
            abq = self._abaqus()  # 同上
            self.last_backend = "abaqus"
            return abq.solve(deck_path, workdir)
        self.last_backend = "law"
        return out

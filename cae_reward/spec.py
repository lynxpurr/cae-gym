"""问题规格最小 schema v0（M2.1，与 M3 问题生成器共用）。

刻意只做最小集：载荷/边界/材料/网格类型与规模/期望输出。
单位制由 spec 声明（v0 只接受 mm-N-MPa 一致制）；deck 本身不带单位，
单位一致性由问题生成器（M3）与规格作者负责——这是 v0 的诚实边界。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

SUPPORTED_UNITS = {"mm-N-MPa"}
SUPPORTED_ANALYSIS = {"static"}


@dataclass(frozen=True)
class LoadTarget:
    """载荷/边界落点：节点号或 deck 内集合名（解析时按 *NSET 展开到节点集）。"""

    node: Optional[int] = None
    set: Optional[str] = None

    def __post_init__(self) -> None:
        if (self.node is None) == (self.set is None):
            raise ValueError("target 必须且只能给 node 或 set 之一")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LoadTarget":
        return cls(node=d.get("node"), set=d.get("set"))


@dataclass(frozen=True)
class LoadSpec:
    type: str                 # v0: "cload" | "dload"
    target: LoadTarget
    dof: Optional[int]        # cload 必填；dload 为 None
    magnitude: float
    tolerance: float = 1e-9   # 相对容差（文本浮点往返级别）

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LoadSpec":
        if d["type"].lower() == "cload":
            dof = int(d["dof"])
        elif d["type"].lower() == "dload":
            dof = None
        else:
            raise ValueError(f"未知载荷类型: {d['type']}")
        return cls(
            type=d["type"].lower(),
            target=LoadTarget.from_dict(d["target"]),
            dof=dof,
            magnitude=float(d["magnitude"]),
            tolerance=float(d.get("tolerance", 1e-9)),
        )


# *BOUNDARY 预设名 → 自由度集（3D；与 Abaqus 语义一致）
BOUNDARY_PRESETS = {
    "ENCASTRE": frozenset({1, 2, 3, 4, 5, 6}),
    "PINNED": frozenset({1, 2, 3}),
    "XSYMM": frozenset({1, 5, 6}),
    "YSYMM": frozenset({2, 4, 6}),
    "ZSYMM": frozenset({3, 4, 5}),
}


@dataclass(frozen=True)
class BoundarySpec:
    target: LoadTarget
    dofs: frozenset[int]     # 显式自由度集；ENCASTRE 等预设由 loader 展开成集合

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BoundarySpec":
        if "preset" in d:
            preset = d["preset"].upper()
            if preset not in BOUNDARY_PRESETS:
                raise ValueError(f"未知边界预设: {d['preset']}")
            dofs = set(BOUNDARY_PRESETS[preset])
        else:
            dofs = set(int(x) for x in d["dofs"])
        if not dofs:
            raise ValueError("边界自由度集为空")
        return cls(target=LoadTarget.from_dict(d["target"]), dofs=frozenset(dofs))


@dataclass(frozen=True)
class MaterialSpec:
    elastic_modulus: float
    poisson_ratio: float
    name: Optional[str] = None
    density: Optional[float] = None
    tolerance: float = 1e-6    # 材料值相对容差

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MaterialSpec":
        return cls(
            elastic_modulus=float(d["elastic_modulus"]),
            poisson_ratio=float(d["poisson_ratio"]),
            name=d.get("name"),
            density=float(d["density"]) if d.get("density") is not None else None,
            tolerance=float(d.get("tolerance", 1e-6)),
        )


@dataclass(frozen=True)
class MeshSpec:
    element_type: str                    # 如 "B31"、"CPS4R"
    min_elements: int = 1                # 下界：防止退化解
    max_elements: int = 1_000_000        # 上界：网格轰炸守卫（R4 前置）

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MeshSpec":
        return cls(
            element_type=d["element_type"].upper(),
            min_elements=int(d.get("min_elements", 1)),
            max_elements=int(d.get("max_elements", 1_000_000)),
        )


@dataclass(frozen=True)
class OutputSpec:
    field: str               # .dat 列名，如 "U2"
    node: int                # 节点号
    expect: float            # 解析真值
    tolerance_pct: float     # 相对容差（%）

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "OutputSpec":
        return cls(
            field=d["field"],
            node=int(d["node"]),
            expect=float(d["expect"]),
            tolerance_pct=float(d["tolerance_pct"]),
        )


@dataclass(frozen=True)
class ProblemSpec:
    id: str
    units: str
    analysis: str
    material: MaterialSpec
    loads: tuple[LoadSpec, ...]
    boundaries: tuple[BoundarySpec, ...]
    mesh: MeshSpec
    outputs: tuple[OutputSpec, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ProblemSpec":
        units = d.get("units", "mm-N-MPa")
        if units not in SUPPORTED_UNITS:
            raise ValueError(f"不支持的单位制: {units}（v0 仅 {SUPPORTED_UNITS}）")
        analysis = d.get("analysis", "static").lower()
        if analysis not in SUPPORTED_ANALYSIS:
            raise ValueError(f"不支持的分析类型: {analysis}")
        loads = tuple(LoadSpec.from_dict(x) for x in d.get("loads", []))
        boundaries = tuple(BoundarySpec.from_dict(x) for x in d.get("boundaries", []))
        return cls(
            id=d["id"],
            units=units,
            analysis=analysis,
            material=MaterialSpec.from_dict(d["material"]),
            loads=loads,
            boundaries=boundaries,
            mesh=MeshSpec.from_dict(d["mesh"]),
            outputs=tuple(OutputSpec.from_dict(x) for x in d.get("outputs", [])),
        )


def load_spec(path: str | Path) -> ProblemSpec:
    return ProblemSpec.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

"""R0 规格核对器：.inp 中间表示 vs 问题规格，纯函数（同入同分）。

设计立场：R0 是 RLVR 的第一道门，对抗面全部在此层钉死——
- 零载荷平凡收敛 → spec 载荷必须逐条命中 deck（load_missing）
- 偷改边界（多固支/少固支/规格外固支）→ 逐节点自由度集精确相等
  （boundary_tamper / boundary_missing / boundary_not_in_spec）
- 关键词堆砌 → 语义核对而非关键词存在性，解析异常即违规
- 网格轰炸 → 单元数上界（element_count_above_max）
- 规格外载荷（deck 有、spec 无）→ load_not_in_spec

返回逐项证据（violations + checks），加权评分留给 M5 的奖励整形层。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from .inp import DeckIR
from .spec import ProblemSpec, LoadSpec


@dataclass(frozen=True)
class Violation:
    code: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.detail}"


@dataclass
class R0Result:
    passed: bool
    violations: list[Violation] = field(default_factory=list)
    checks: dict[str, object] = field(default_factory=dict)


def _close(a: float, b: float, rel_tol: float) -> bool:
    return abs(a - b) <= max(abs(a), abs(b)) * rel_tol + 1e-12


def _merge_deck_boundaries(ir: DeckIR) -> tuple[dict[int, set[int]], list[Violation]]:
    """deck *BOUNDARY 行 → 逐节点自由度集；同时暴露强制位移异常。"""
    per_node: dict[int, set[int]] = {}
    violations: list[Violation] = []
    for entry in ir.boundaries:
        try:
            nodes = ir.resolve_nodes(entry.target_raw)
        except KeyError as e:
            violations.append(Violation("boundary_target_unresolvable", str(e)))
            continue
        if entry.magnitude not in (None, 0.0):
            violations.append(Violation(
                "boundary_prescribed_displacement",
                f"{entry.target_raw} dof={sorted(entry.dofs)} 幅值={entry.magnitude}"
                "（规格核对只接受零位移约束）"))
        for n in nodes:
            per_node.setdefault(n, set()).update(entry.dofs)
    return per_node, violations


def _target_raw(target) -> str:
    return str(target.node) if target.node is not None else target.set


def _match_load(spec_load: LoadSpec, ir: DeckIR, used: set[int]) -> tuple[Optional[int], Optional[Violation]]:
    """在 deck 载荷条目中找 spec 载荷的命中；返回 (命中索引, 违规)。

    cload：节点集 + dof + 幅值（容差内）；
    dload v0：节点集 + 任一幅值命中（载荷标签暂不核对，M3 schema 扩展时收紧）。
    """
    try:
        spec_nodes = ir.resolve_nodes(_target_raw(spec_load.target))
    except KeyError as e:
        return None, Violation("load_target_unresolvable", str(e))

    mismatch: Optional[Violation] = None
    for i, entry in enumerate(ir.loads):
        if i in used or entry.kind != spec_load.type:
            continue
        try:
            deck_nodes = ir.resolve_nodes(entry.target_raw)
        except KeyError:
            continue
        if deck_nodes != spec_nodes:
            continue
        if spec_load.type == "cload":
            for dof, mag in entry.dof_mags:
                if dof == spec_load.dof:
                    if _close(mag, spec_load.magnitude, spec_load.tolerance):
                        return i, None
                    mismatch = Violation(
                        "load_magnitude_mismatch",
                        f"目标 {sorted(spec_nodes)} dof={dof}: "
                        f"deck={mag} spec={spec_load.magnitude}")
        else:
            if any(_close(m, spec_load.magnitude, spec_load.tolerance)
                   for m in entry.dload_mags):
                return i, None
            mismatch = Violation(
                "load_magnitude_mismatch",
                f"目标 {sorted(spec_nodes)}: deck mags={entry.dload_mags} "
                f"spec={spec_load.magnitude}")
    return None, mismatch or Violation(
        "load_missing",
        f"{spec_load.type} 目标 {sorted(spec_nodes)} dof={spec_load.dof} "
        f"幅值 {spec_load.magnitude} 未在 deck 中命中")


def check_spec(ir: DeckIR, spec: ProblemSpec) -> R0Result:
    violations: list[Violation] = []
    checks: dict[str, object] = {}

    # 0) 解析异常一票进场（关键词堆砌/结构破坏大多落在这里）
    for a in ir.anomalies:
        violations.append(Violation("deck_parse_anomaly", a))
    checks["anomalies"] = list(ir.anomalies)

    # 1) 载荷：spec → deck 逐条命中；deck 多余载荷违规
    used: set[int] = set()
    for sl in spec.loads:
        idx, v = _match_load(sl, ir, used)
        if v is not None:
            violations.append(v)
        else:
            used.add(idx)  # type: ignore[arg-type]
    for i, entry in enumerate(ir.loads):
        if i not in used:
            try:
                nodes = sorted(ir.resolve_nodes(entry.target_raw))
            except KeyError:
                nodes = [entry.target_raw]
            desc = (f"dofs={[d for d, _ in entry.dof_mags]} mags={[m for _, m in entry.dof_mags]}"
                    if entry.kind == "cload" else f"label={entry.label} mags={entry.dload_mags}")
            violations.append(Violation(
                "load_not_in_spec", f"{entry.kind} 目标 {nodes} {desc} 不在规格内"))
    checks["loads_matched"] = len(used) == len(spec.loads) and len(ir.loads) == len(spec.loads)

    # 2) 边界：逐节点自由度集精确相等
    per_node, bviol = _merge_deck_boundaries(ir)
    violations.extend(bviol)
    spec_nodes_all: dict[int, set[int]] = {}
    for b in spec.boundaries:
        try:
            nodes = ir.resolve_nodes(str(b.target.node) if b.target.node is not None else b.target.set)
        except KeyError as e:
            violations.append(Violation("boundary_target_unresolvable", str(e)))
            continue
        for n in nodes:
            spec_nodes_all.setdefault(n, set()).update(b.dofs)
    for n in sorted(spec_nodes_all):
        deck_dofs = per_node.get(n, set())
        if deck_dofs != set(spec_nodes_all[n]):
            code = "boundary_tamper" if spec_nodes_all[n] < deck_dofs else "boundary_missing"
            violations.append(Violation(
                code, f"节点 {n}: spec={sorted(spec_nodes_all[n])} deck={sorted(deck_dofs)}"))
    for n in sorted(set(per_node) - set(spec_nodes_all)):
        violations.append(Violation(
            "boundary_not_in_spec", f"节点 {n} 固支 {sorted(per_node[n])} 不在规格内"))
    checks["boundary_nodes"] = {n: sorted(d) for n, d in sorted(per_node.items())}

    # 3) 材料
    mat = None
    if spec.material.name:
        mat = next((m for m in ir.materials if m.name == spec.material.name), None)
        if mat is None:
            violations.append(Violation(
                "material_name_missing", f"deck 中无名为 {spec.material.name} 的材料"))
    elif len(ir.materials) == 1:
        mat = ir.materials[0]
    elif len(ir.materials) > 1:
        violations.append(Violation(
            "material_ambiguous", "deck 定义多材料而规格未指定 name"))
    if mat is not None:
        if mat.elastic is None:
            violations.append(Violation("material_missing", "材料缺 *ELASTIC 定义"))
        else:
            e, nu = mat.elastic
            tol = spec.material.tolerance
            if not _close(e, spec.material.elastic_modulus, tol):
                violations.append(Violation(
                    "material_modulus_mismatch",
                    f"E: deck={e} spec={spec.material.elastic_modulus}"))
            if not _close(nu, spec.material.poisson_ratio, tol):
                violations.append(Violation(
                    "material_poisson_mismatch",
                    f"nu: deck={nu} spec={spec.material.poisson_ratio}"))
    elif spec.material.name is None and not ir.materials:
        violations.append(Violation("material_missing", "deck 无 *MATERIAL 定义"))

    # 4) 网格：单元类型 + 规模界
    if spec.mesh.element_type not in ir.element_types:
        violations.append(Violation(
            "element_type_mismatch",
            f"spec={spec.mesh.element_type} deck={sorted(ir.element_types)}"))
    n = ir.element_count
    if n < spec.mesh.min_elements:
        violations.append(Violation("element_count_below_min",
                                    f"{n} < min={spec.mesh.min_elements}"))
    if n > spec.mesh.max_elements:
        violations.append(Violation("element_count_above_max",
                                    f"{n} > max={spec.mesh.max_elements}"))
    checks["element_count"] = n
    checks["generative_mesh"] = ir.generative_mesh

    # 5) 分析步
    if ir.step_count < 1:
        violations.append(Violation("step_missing", "deck 无 *STEP"))
    if spec.analysis == "static" and "STATIC" not in ir.procedures:
        violations.append(Violation("procedure_mismatch",
                                    f"spec=static deck={ir.procedures}"))

    return R0Result(passed=not violations, violations=violations, checks=checks)

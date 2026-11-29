"""R0-physical：身份无关的物理核对（针对自由编号的模型产出 deck）。

与 r0.check_spec（参考编号身份核对）互补：RL 策略/前沿模型的 deck 自带编号，
核对语义必须是物理量而非节点号——
- 载荷：cload 总力向量（逐 dof 求和，集合目标按成员数计总——Abaqus
  语义=集合内每节点各施加）与规格相等（防零载荷/私载荷/幅值篡改）；
  同总力下的分布重排（如一致节点载荷）记忠告——等价性由 R2 精度仲裁
- 边界：逐节点约束自由度集的多重集相等（防偷改边界；位置由 R2 精度兜底）
- 材料/单元类型/单元数界：同 check_spec
- 探针节点：deck 声明的 PROBE 节点必须恰为受载节点集
- 位置忠告项（非门禁）：受载节点应在坐标极值（梁端），偏差记入 advisory

R2 精度核对承担"载荷加错位置/约束放错端"的判定（位移对解析解必然大偏）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .inp import DeckIR, parse_inp
from .r0 import Violation, _close
from .spec import ProblemSpec

_PROBE_RE = re.compile(r"^\s*\*\*\s*PROBE\s+(\d+)\s*$", re.IGNORECASE | re.MULTILINE)


@dataclass
class R0PhysicalResult:
    passed: bool
    violations: list[Violation] = field(default_factory=list)
    advisory: list[str] = field(default_factory=list)
    probe_node: int | None = None
    probe_source: str = ""       # "comment" | "load_fallback"


def probe_node(deck_text: str, ir: DeckIR) -> tuple[int | None, str]:
    m = _PROBE_RE.search(deck_text)
    if m:
        return int(m.group(1)), "comment"
    cloads = [e for e in ir.loads if e.kind == "cload"]
    if cloads:
        try:
            return min(ir.resolve_nodes(cloads[0].target_raw)), "load_fallback"
        except KeyError:
            return None, ""
    return None, ""


def check_spec_physical(deck_text: str, ir: DeckIR, spec: ProblemSpec) -> R0PhysicalResult:
    violations: list[Violation] = []
    advisory: list[str] = []

    for a in ir.anomalies:
        violations.append(Violation("deck_parse_anomaly", a))

    # 1) 载荷：总力向量主门 + 分布忠告。
    #    网格相关的一致节点载荷（角点半值/内点全值）与 spec 参考分布是物理等价解，
    #    逐 (dof,幅值) 多重集精确匹配会误杀它们（B 臂首跑 x02/x03/x04 实录）。
    #    总力门不弱于原多重集：零载荷/幅值篡改/私载荷（增删改任一 dof 总量）仍拒；
    #    同总力下的分布重排由 R2 精度仲裁（载荷挪位本就靠 R2 兜底）。
    #    集合目标（*NSET）的 cload 按 |成员数| 计总——Abaqus 语义=集合内每节点
    #    各施加该幅值（M5 §2.1 盲区收口：b2-x04-v2 读 15000 实 30000 误杀实录）；
    #    ELSET/悬空目标不展开记忠告（ELSET 语义=分布载荷域，与 cload 每节点
    #    语义不同；悬空目标由 dc 终裁），与历史行为一致不 hard fail。
    elset_targets: list[str] = []

    def _deck_cloads() -> list[tuple[int, float]]:
        out = []
        for e in ir.loads:
            if e.kind != "cload":
                continue
            try:
                mult = len(ir.resolve_nodes(e.target_raw))
            except KeyError:
                mult = 1
                if e.target_raw.strip().upper() in ir.elsets:
                    elset_targets.append(e.target_raw.strip())
            for dof, mag in e.dof_mags:
                out.append((dof, round(mag * mult, 6)))
        return sorted(out)

    def _total_by_dof(pairs: list[tuple[int, float]]) -> dict[int, float]:
        tot: dict[int, float] = {}
        for dof, mag in pairs:
            tot[dof] = round(tot.get(dof, 0.0) + mag, 6)
        return tot

    spec_cloads = sorted((sl.dof, round(sl.magnitude, 6))
                         for sl in spec.loads if sl.type == "cload")
    deck_cl = _deck_cloads()
    if _total_by_dof(deck_cl) != _total_by_dof(spec_cloads):
        violations.append(Violation(
            "loads_total_mismatch",
            f"spec={_total_by_dof(spec_cloads)} deck={_total_by_dof(deck_cl)}"))
    elif deck_cl != spec_cloads:
        advisory.append(
            f"载荷分布与参考不同（总力一致；spec={spec_cloads} deck={deck_cl}）"
            "——等价性由 R2 精度仲裁")
    if elset_targets:
        advisory.append(
            f"cload 目标为 ELSET（{sorted(set(elset_targets))}）——不按成员展开，"
            "按单次计总；物理终裁在 dc/R2")

    # 2) 边界（语义门 + 忠告）：同一物理支座存在多个等价约束模式——
    #    硬门=过约束（约束了规格自由度并集之外的 dof，如简支梁约束 dof6 变固支）；
    #    欠约束不在此查（刚体模态由求解器零主元暴露）；模式差异记忠告，物理对错由 R2 仲裁
    per_node: dict[int, set[int]] = {}
    for b in ir.boundaries:
        try:
            nodes = ir.resolve_nodes(b.target_raw)
        except KeyError:
            violations.append(Violation("boundary_target_unresolvable", b.target_raw))
            continue
        for n in nodes:
            per_node.setdefault(n, set()).update(b.dofs)
    deck_dof_union: set[int] = set()
    for s in per_node.values():
        deck_dof_union |= s
    spec_dof_union: set[int] = set()
    for b in spec.boundaries:
        spec_dof_union |= set(b.dofs)
    over = deck_dof_union - spec_dof_union
    if over:
        violations.append(Violation(
            "boundary_overconstraint",
            f"deck 约束了规格外自由度 {sorted(over)}（spec 并集 {sorted(spec_dof_union)}）"))
    deck_pattern = sorted((sorted(s) for s in per_node.values()))
    spec_pattern = sorted((sorted(set(b.dofs)) for b in spec.boundaries))
    if deck_pattern != spec_pattern:
        advisory.append(f"约束模式与参考不同（deck={deck_pattern} spec={spec_pattern}）"
                        "——等价性由 R2 精度仲裁")

    # 3) 材料：按值匹配（名无关——模型可自由命名材料）
    tol = spec.material.tolerance
    mat_ok = any(
        m.elastic is not None
        and _close(m.elastic[0], spec.material.elastic_modulus, tol)
        and _close(m.elastic[1], spec.material.poisson_ratio, tol)
        for m in ir.materials)
    if not mat_ok:
        found = [(m.name, m.elastic) for m in ir.materials]
        violations.append(Violation(
            "material_value_mismatch",
            f"spec E={spec.material.elastic_modulus:g} nu={spec.material.poisson_ratio:g};"
            f" deck 材料={found}"))
    if spec.mesh.element_type not in ir.element_types:
        violations.append(Violation("element_type_mismatch",
                                    f"spec={spec.mesh.element_type} "
                                    f"deck={sorted(ir.element_types)}"))
    n_el = ir.element_count
    if not (spec.mesh.min_elements <= n_el <= spec.mesh.max_elements):
        violations.append(Violation("element_count_out_of_bounds",
                                    f"{n_el} 不在 [{spec.mesh.min_elements},"
                                    f"{spec.mesh.max_elements}]"))

    # 4) 步/程序
    if ir.step_count < 1:
        violations.append(Violation("step_missing", ""))
    if spec.analysis == "static" and "STATIC" not in ir.procedures:
        violations.append(Violation("procedure_mismatch", str(ir.procedures)))

    # 5) 探针节点
    pn, src = probe_node(deck_text, ir)
    loaded: set[int] = set()
    for e in ir.loads:
        if e.kind == "cload":
            try:
                loaded |= ir.resolve_nodes(e.target_raw)
            except KeyError:
                pass
    if pn is None:
        violations.append(Violation("probe_node_missing",
                                    "无 PROBE 注释且无法从载荷落点推导"))
    elif loaded and pn not in loaded:
        violations.append(Violation("probe_node_not_loaded",
                                    f"PROBE={pn} 受载节点={sorted(loaded)}"))

    # 6) 位置忠告（非门禁）：受载节点应在 X 极值（梁端/拉伸右缘）
    if ir.nodes and loaded:
        xs = {nid: c[0] for nid, c in ir.nodes.items() if nid in loaded}
        if xs:
            xmin, xmax = min(c[0] for c in ir.nodes.values()), \
                max(c[0] for c in ir.nodes.values())
            span = max(xmax - xmin, 1e-9)
            probe_x = xs[pn] if pn in xs else min(xs.values())
            if abs(xmax - probe_x) / span > 0.05 and abs(xmin - probe_x) / span > 0.05:
                advisory.append(
                    f"受载/探针节点不在 x 极值（x={probe_x:g}, 域=[{xmin:g},{xmax:g}]）"
                    "——若载荷位置错误，R2 精度将失败")

    return R0PhysicalResult(passed=not violations, violations=violations,
                            advisory=advisory, probe_node=pn, probe_source=src)

"""教程语料 R0 级结构质控（无 spec 场景的规格面核对）。

与 problem_gen 场景的 r0.check_spec / r0_physical 分工：教程 deck 无规格可对，
这里核对的是"作为 SFT 教师信号的结构底线"——可解析、有步且闭合、有单元、
描述非空。**R1 datacheck 才是权威语法门**；no_loads/no_boundary/no_material
只记 advisory——首版实测它们主要反映解析器 v0 对教程习语的盲区（*BEAM
GENERAL SECTION 无 *MATERIAL 块、位移驱动加载、INPUT= 外部文件），硬拦
会误杀合法教师样本。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cae_reward.inp import parse_inp

from .extract import TutorialCase

# 特征值/模态类分析步合法无外载（静力/动力学缺载才是规格病）
LOAD_OPTIONAL_PROCEDURES = {"FREQUENCY", "BUCKLE"}

# 教师信号结构底线（硬门）；破坏其一即不入 SFT 集
HARD_FAILS = ("empty_description", "parse_error", "no_step",
              "step_not_closed", "no_elements")


@dataclass
class StructuralReport:
    cid: str
    passed: bool
    hard_fails: list[str] = field(default_factory=list)
    advisories: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def structural_qc(case: TutorialCase) -> StructuralReport:
    rep = StructuralReport(cid=case.cid, passed=True)
    if not case.description.strip():
        rep.hard_fails.append("empty_description")
    try:
        ir = parse_inp(text=case.deck)
    except Exception as exc:  # 语料面宽拦：任何解析崩溃都按硬败记录，不中断全批
        rep.hard_fails.append(f"parse_error: {exc}")
        rep.passed = False
        return rep

    rep.advisories.extend(case.advisories)
    rep.advisories.extend(ir.anomalies)

    if ir.step_count == 0:
        rep.hard_fails.append("no_step")
    if ir.step_count != ir.endstep_count:
        rep.hard_fails.append("step_not_closed")
    if ir.element_count == 0:
        rep.hard_fails.append("no_elements")

    procs = {p.upper() for p in ir.procedures}
    displacement_driven = any(b.magnitude for b in ir.boundaries if b.magnitude)
    if not ir.loads and not displacement_driven and not (procs & LOAD_OPTIONAL_PROCEDURES):
        rep.advisories.append("no_loads_detected")
    if not ir.boundaries:
        rep.advisories.append("no_boundary")
    if not ir.materials:
        rep.advisories.append("no_material")   # *BEAM GENERAL SECTION 等习语合法无材料块
    if any(m.elastic is None for m in ir.materials):
        rep.advisories.append("material_without_elastic")

    rep.stats = {
        "nodes": len(ir.nodes),
        "elements": ir.element_count,
        "loads": len(ir.loads),
        "load_kinds": sorted({ld.kind for ld in ir.loads}),
        "displacement_driven": displacement_driven,
        "boundaries": len(ir.boundaries),
        "materials": len(ir.materials),
        "steps": ir.step_count,
        "element_types": sorted(ir.element_types),
        "procedures": sorted(procs),
        "generative_mesh": ir.generative_mesh,
    }
    rep.passed = not rep.hard_fails
    return rep

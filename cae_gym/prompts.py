"""prompt 与纠错反馈渲染（A 臂 runner 与 gym episode 共用）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cae_reward import ProblemSpec
    from cae_reward.r0_physical import R0PhysicalResult
    from cae_reward.r1 import R1RunResult
    from cae_reward.r2 import R2Result

# ---- A 臂/gym 首轮题面（自 scripts/run_frontier_zeroshot.py 迁入，行为不变） ----

from problem_gen.batch1 import DEFINITIONS
from problem_gen.batch2 import DEFINITIONS as DEFINITIONS_B2

PARAMS = {d["pid"]: d for d in DEFINITIONS + DEFINITIONS_B2}


def _common(reqs: list[str]) -> str:
    return "\n".join(f"{i}. {r}" for i, r in enumerate([
        "Output ONLY the complete .inp file inside a single ``` fenced code block.",
        "Define the model with explicit *NODE and *ELEMENT data at top level (no *PART/*ASSEMBLY).",
        "Apply boundary conditions and the load inside a *STEP with *STATIC.",
        "Ensure the model has no unconstrained rigid-body modes.",
        "Request node output via *NODE PRINT for the measurement node (variable U).",
        "End the file with a comment line exactly: `** PROBE <n>` where <n> is the node number at the loaded/outer measurement location.",
        "No *HISTORY OUTPUT. Units are mm-N-MPa.",
    ] + reqs, start=1))


def render_prompt(pid: str, p: dict) -> str:
    E, nu = p["E"], p["nu"]
    if p["fn"] == "cantilever_b31":
        d = p.get("dof", 2)
        direction = {2: "negative Y (downward, −Y)", 3: "positive Z (+Z)"}[d]
        return f"""Write an Abaqus 2024 input file (.inp) for this static structural problem.

Cantilever beam: length L = {p['L']:g} mm along the X axis (root at x=0), square cross-section {p['h']:g} mm x {p['h']:g} mm.
Material: linear elastic, E = {E:g} MPa, Poisson ratio nu = {nu:g}.
Boundary: root end (x=0) fully clamped (all 6 DOF fixed).
Load: concentrated force P = {abs(p['P']):g} N in {direction}, applied at the free tip (x=L).
Mesh: B31 beam elements along the length, at least 8 elements.
Measure: the translational displacement (DOF {d}) at the loaded tip node.

{_common(["Element type must be B31."])}"""
    if p["fn"] == "ssbeam_b31":
        a = p["L"] * p["frac"]
        return f"""Write an Abaqus 2024 input file (.inp) for this static structural problem.

Simply supported beam: length L = {p['L']:g} mm along the X axis, square cross-section {p['h']:g} mm x {p['h']:g} mm.
Material: linear elastic, E = {E:g} MPa, Poisson ratio nu = {nu:g}.
Supports: pin at x=0 (translations fixed), roller at x=L (vertical translation fixed).
Constraint rule: do NOT fully clamp either support — the in-plane bending rotation (DOF 6) must remain FREE at both supports (constraining it turns the beam statically indeterminate and the deck will be rejected). At the supports you may fix translational DOFs, and at the pin also DOFs 4-5 if needed to remove rigid-body modes.
Load: concentrated force P = {abs(p['P']):g} N downward (−Y) applied at x = {a:g} mm.
Mesh: B31 beam elements, at least 8 elements.
Measure: vertical displacement (DOF 2) at the loaded node.

{_common(["Element type must be B31."])}"""
    if p["fn"] == "torsion_shaft_b31":
        direction = "+X (counterclockwise when viewed from +X looking toward origin)" \
            if p["T"] > 0 else "−X (clockwise when viewed from +X looking toward origin)"
        sign = "+" if p["T"] > 0 else "−"
        return f"""Write an Abaqus 2024 input file (.inp) for this static structural problem.

Torsion shaft: length L = {p['L']:g} mm along the X axis (fixed end at x=0), solid circular cross-section diameter d = {p['d']:g} mm.
Material: linear elastic, E = {E:g} MPa, Poisson ratio nu = {nu:g}.
Boundary: end at x=0 fully clamped (all 6 DOF fixed).
Load: concentrated torque of magnitude {abs(p['T']):g} N·mm, torque vector pointing in {direction}, applied at the free end (x=L) — a *CLOAD on rotation DOF 4 with signed value {sign}{abs(p['T']):g}.
Mesh: B31 beam elements along the length, at least 8 elements.
Measure: twist rotation UR1 (rotation about X) at the loaded end node.

{_common(["Element type must be B31."])}"""
    return f"""Write an Abaqus 2024 input file (.inp) for this static structural problem.

Plane-stress rectangular membrane: in-plane dimensions {p['Lx']:g} mm (X) x {p['Ly']:g} mm (Y), thickness {p['t']:g} mm.
Material: linear elastic, E = {E:g} MPa, Poisson ratio nu = {nu:g}.
Boundary: left edge (x=0) restrained in X; one left-edge node also fixed in Y to prevent rigid motion.
Load: uniform tensile traction sigma = {p['sigma']:g} MPa on the right edge (x={p['Lx']:g}), applied as consistent nodal forces in +X (total force = sigma * {p['Ly']:g} * {p['t']:g} N split over the right-edge nodes).
Mesh: CPS4R plane-stress elements (a single element is acceptable).
Measure: X displacement (DOF 1) at a loaded right-edge node.

{_common(["Element type must be CPS4R."])}"""


def render_prompt_for_spec(spec: "ProblemSpec") -> str:
    if spec.id not in PARAMS:
        raise KeyError(f"spec {spec.id} 不在 batch1/batch2 定义表（gym v0 只服务这两批）")
    return render_prompt(spec.id, PARAMS[spec.id])


# ---- 纠错反馈（gym 第 k>1 轮的观察） ----

def render_feedback(*, r0: "R0PhysicalResult" = None,
                    dc: "R1RunResult" = None,
                    r2: "R2Result" = None) -> str:
    parts = ["Your previous .inp was rejected by the verification pipeline. Fix it and "
             "output the complete corrected .inp again (single ``` fenced block).",
             "IMPORTANT: make the MINIMAL change that fixes the diagnosis below. Keep "
             "the geometry, mesh density, material, node/element numbering and every "
             "other part of your previous .inp unchanged unless the diagnosis flags it.",
             "Diagnosis:"]
    if r0 is not None and not r0.passed:
        parts.append("- Physical spec check (R0) FAILED:")
        parts += [f"  - {v}" for v in r0.violations[:8]]
        if r0.advisory:
            parts += [f"  - note: {a}" for a in r0.advisory[:3]]
        parts.append("The deck was NOT solved: fix the listed physical mismatches "
                     "(loads/boundaries/material/mesh/probe) exactly as specified.")
        return "\n".join(parts)
    parts.append("- Physical spec check (R0): passed.")
    if dc is not None:
        parts.append("- Abaqus datacheck FAILED with errors:")
        parts += [f"  - {e}" for e in dc.errors[:6]]
        parts.append("Fix the keyword/data errors the solver reported (it names the "
                     "keyword and line).")
        return "\n".join(parts)
    if r2 is not None:
        if r2.passed:
            parts.append("- Solve converged and results are within tolerance. DONE.")
        else:
            parts.append("- Solve/accuracy check FAILED:")
            parts += [f"  - {f}" for f in r2.failures[:6]]
            if r2.values:
                # 数值化反馈（B 臂实录：无数值反馈致模型盲改、dof 漂移死循环）
                parts.append("Measured vs expected at the probe node "
                             "(fix the direction and magnitude indicated):")
                for key, v in r2.values.items():
                    rel = float(v["rel_err_pct"])
                    direction = "larger" if rel > 0 else "smaller"
                    parts.append(
                        f"  - {key}: measured {float(v['value']):.6g}, expected "
                        f"{float(v['expect']):.6g} — measured is {abs(rel):.2f}% "
                        f"{direction} than expected "
                        f"(tolerance {float(v.get('tolerance_pct', 0)):.2f}%).")
            parts.append("Check load position/magnitude, constraints, units "
                         "(mm-N-MPa) and the PROBE node.")
    return "\n".join(parts)

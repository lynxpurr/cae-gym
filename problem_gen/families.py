"""四族问题生成器：params → (spec_dict, deck_text)。

batch1 诚实边界：梁族全部方形截面（w=h）——避开 RECT 非对称截面的 n1 方向
歧义，待定向验证后再引入；扭转用 CIRC 无方向性问题。deck 语法与 M1 冒烟三题
同构（已双机实证），网格全显式节点/单元（生成式 *NGEN/*ELGEN 语法 M3 本体引入）。
"""

from __future__ import annotations

from typing import Any

from . import analytic

UNITS = "mm-N-MPa"


def _beam_deck(pid: str, desc: str, analytic_note: str, nelem: int, L: float,
               E: float, nu: float, section_kind: str, section_data: str,
               nsets: str, boundary: str, load_lines: list[str],
               print_set: str) -> str:
    step = L / nelem
    node_lines = "\n".join(f"{i + 1}, {i * step:.6g}, 0., 0." for i in range(nelem + 1))
    elem_lines = "\n".join(f"{i}, {i}, {i + 1}" for i in range(1, nelem + 1))
    return f"""*HEADING
{pid} {desc}
{analytic_note}
*NODE
{node_lines}
*ELEMENT, TYPE=B31, ELSET=BEAM
{elem_lines}
*MATERIAL, NAME=MAT
*ELASTIC
{E:.6g}, {nu:.6g}
*BEAM SECTION, ELSET=BEAM, MATERIAL=MAT, SECTION={section_kind}
{section_data}
0., 0., 1.
{nsets}
{boundary}
*STEP
*STATIC
*CLOAD
{chr(10).join(load_lines)}
*NODE PRINT, NSET={print_set}
U,
*END STEP
"""


def cantilever_b31(pid: str, *, L: float, h: float, E: float, nu: float,
                   P: float, dof: int = 2, nelem: int | None = None) -> dict[str, Any]:
    nelem = nelem or max(8, round(L / 10))
    delta = analytic.cantilever_tip(P, L, h, E, nu)
    field = {2: "U2", 3: "U3"}[dof]
    spec = {
        "id": pid, "units": UNITS, "analysis": "static",
        "material": {"name": "MAT", "elastic_modulus": E, "poisson_ratio": nu},
        "loads": [{"type": "cload", "target": {"node": nelem + 1}, "dof": dof,
                   "magnitude": P}],
        "boundaries": [{"target": {"set": "BASE"}, "preset": "ENCASTRE"}],
        "mesh": {"element_type": "B31", "min_elements": 8, "max_elements": 100000},
        "outputs": [{"field": field, "node": nelem + 1, "expect": delta,
                     "tolerance_pct": 2.5}],
    }
    deck = _beam_deck(
        pid, f"cantilever B31 L={L:g} h={h:g} E={E:g} P={P:g} dof{dof}",
        f"Analytic(Timoshenko): {field}_tip = PL^3/3EI + PL/GAs, As=A/1.2",
        nelem, L, E, nu, "RECT", f"{h:.6g}, {h:.6g}",
        nsets="*NSET, NSET=BASE\n1,\n*NSET, NSET=TIP\n" + f"{nelem + 1},",
        boundary="*BOUNDARY\nBASE, ENCASTRE",
        load_lines=[f"{nelem + 1}, {dof}, {P:.6g}"], print_set="TIP")
    return {"spec": spec, "deck": deck, "family": "cantilever_b31"}


def ssbeam_b31(pid: str, *, L: float, h: float, E: float, nu: float,
               P: float, frac: float) -> dict[str, Any]:
    # nelem 取 12 的倍数且 ≥12：保证 frac∈{1/2,1/3,1/4} 的载荷位置恰落在节点上
    nelem = max(12, 12 * (int(max(L / 10, 12)) // 12 + (1 if max(L / 10, 12) % 12 else 0)))
    a = L * frac
    load_node = round(frac * nelem) + 1
    assert abs(frac * nelem - round(frac * nelem)) < 1e-9, \
        f"frac={frac} 不落在 nelem={nelem} 的节点上"
    delta = analytic.ssbeam_under_load(P, L, a, h, E, nu)
    spec = {
        "id": pid, "units": UNITS, "analysis": "static",
        "material": {"name": "MAT", "elastic_modulus": E, "poisson_ratio": nu},
        "loads": [{"type": "cload", "target": {"node": load_node}, "dof": 2,
                   "magnitude": P}],
        # 平面理想化：出面 dof 3/4/5 显式约束（否则刚体模态靠求解器运气，
        # 实证：仅约束 1/2 时非中载题零主元中止，中载题带奇异警告侥幸完成）
        "boundaries": [
            {"target": {"node": 1}, "dofs": [1, 2, 3, 4, 5]},
            {"target": {"node": nelem + 1}, "dofs": [2, 3]}],
        "mesh": {"element_type": "B31", "min_elements": 8, "max_elements": 100000},
        "outputs": [{"field": "U2", "node": load_node, "expect": delta,
                     "tolerance_pct": 2.5}],
    }
    deck = _beam_deck(
        pid, f"simply supported B31 L={L:g} h={h:g} E={E:g} P={P:g} at a={a:g}",
        "Analytic(Timoshenko): U2@load = Pa^2b^2/3EIL + Pab/LGAs, As=A/1.2",
        nelem, L, E, nu, "RECT", f"{h:.6g}, {h:.6g}",
        nsets=f"*NSET, NSET=LOADN\n{load_node},",
        boundary=f"*BOUNDARY\n1, 1, 5\n{nelem + 1}, 2, 3",
        load_lines=[f"{load_node}, 2, {P:.6g}"], print_set="LOADN")
    return {"spec": spec, "deck": deck, "family": "ssbeam_b31"}


def torsion_shaft_b31(pid: str, *, L: float, d: float, E: float, nu: float,
                      T: float) -> dict[str, Any]:
    nelem = max(8, round(L / 10))
    theta = analytic.shaft_twist(T, L, d, E, nu)
    spec = {
        "id": pid, "units": UNITS, "analysis": "static",
        "material": {"name": "MAT", "elastic_modulus": E, "poisson_ratio": nu},
        "loads": [{"type": "cload", "target": {"node": nelem + 1}, "dof": 4,
                   "magnitude": T}],
        "boundaries": [{"target": {"set": "BASE"}, "preset": "ENCASTRE"}],
        "mesh": {"element_type": "B31", "min_elements": 8, "max_elements": 100000},
        "outputs": [{"field": "UR1", "node": nelem + 1, "expect": theta,
                     "tolerance_pct": 3.0}],
    }
    deck = _beam_deck(
        pid, f"torsion shaft B31 CIRC L={L:g} d={d:g} E={E:g} T={T:g}",
        "Analytic: UR1_tip = TL/GJ, J=pi*d^4/32 (St.Venant, circular exact)",
        nelem, L, E, nu, "CIRC", f"{d / 2:.6g}",
        nsets="*NSET, NSET=BASE\n1,\n*NSET, NSET=TIP\n" + f"{nelem + 1},",
        boundary="*BOUNDARY\nBASE, ENCASTRE",
        load_lines=[f"{nelem + 1}, 4, {T:.6g}"], print_set="TIP")
    return {"spec": spec, "deck": deck, "family": "torsion_shaft_b31"}


def tension_cps4r(pid: str, *, Lx: float, Ly: float, t: float, sigma: float,
                  E: float, nu: float) -> dict[str, Any]:
    p_each = sigma * Ly * t / 2.0
    u1 = analytic.uniaxial_U1(sigma, Lx, E)
    u2 = analytic.uniaxial_U2_contraction(sigma, Ly, E, nu)
    spec = {
        "id": pid, "units": UNITS, "analysis": "static",
        "material": {"name": "MAT", "elastic_modulus": E, "poisson_ratio": nu},
        "loads": [
            {"type": "cload", "target": {"node": 2}, "dof": 1, "magnitude": p_each},
            {"type": "cload", "target": {"node": 3}, "dof": 1, "magnitude": p_each}],
        "boundaries": [
            {"target": {"node": 1}, "dofs": [1, 2]},
            {"target": {"node": 4}, "dofs": [1]}],
        "mesh": {"element_type": "CPS4R", "min_elements": 1, "max_elements": 100000},
        "outputs": [
            {"field": "U1", "node": 2, "expect": u1, "tolerance_pct": 1.5},
            {"field": "U2", "node": 3, "expect": u2, "tolerance_pct": 1.5}],
    }
    deck = f"""*HEADING
{pid} uniaxial tension CPS4R {Lx:g}x{Ly:g}x{t:g} E={E:g} sigma={sigma:g}
Analytic: U1 = sigma*Lx/E ; U2 = -nu*sigma*Ly/E
*NODE
1, 0., 0.
2, {Lx:.6g}, 0.
3, {Lx:.6g}, {Ly:.6g}
4, 0., {Ly:.6g}
*ELEMENT, TYPE=CPS4R, ELSET=EALL
1, 1, 2, 3, 4
*SOLID SECTION, ELSET=EALL, MATERIAL=MAT
{t:.6g}
*MATERIAL, NAME=MAT
*ELASTIC
{E:.6g}, {nu:.6g}
*NSET, NSET=RIGHT
2, 3,
*BOUNDARY
1, 1, 1
1, 2, 2
4, 1, 1
*STEP
*STATIC
*CLOAD
2, 1, {p_each:.6g}
3, 1, {p_each:.6g}
*NODE PRINT, NSET=RIGHT
U,
*END STEP
"""
    return {"spec": spec, "deck": deck, "family": "tension_cps4r"}

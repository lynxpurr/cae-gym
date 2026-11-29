"""解析解公式（Timoshenko 剪切修正，与 M1 实测口径同源）。

约定：矩形截面剪切面积 A_s = A/1.2（M1-S1/S3 双题验证 <0.1% 吻合）；
圆轴扭转 J = πd⁴/32（St. Venant 均匀扭矩下圆形截面精确，无剪切修正项）；
CPS4R 单元单向拉伸精确（含 Poisson 横缩）。
"""

from __future__ import annotations

import math

SHEAR_FACTOR_RECT = 1.2


def shear_stiffness(E: float, nu: float) -> float:
    return E / (2.0 * (1.0 + nu))


def cantilever_tip(P: float, L: float, h: float, E: float, nu: float,
                   w: float | None = None) -> float:
    """悬臂梁端部集中力：δ = PL³/3EI + PL/(G·A_s)。方形截面 w=h（batch1 边界）。"""
    w = w if w is not None else h
    I = w * h ** 3 / 12.0
    A_s = w * h / SHEAR_FACTOR_RECT
    G = shear_stiffness(E, nu)
    return P * L ** 3 / (3.0 * E * I) + P * L / (G * A_s)


def ssbeam_under_load(P: float, L: float, a: float, h: float, E: float, nu: float,
                      w: float | None = None) -> float:
    """简支梁集中力作用点挠度：δ = P a²b²/(3EIL) + Pab/(L·G·A_s)，b=L−a。
    a=L/2 时退化为 PL³/48EI + PL/4GAs（M1-S3 验证 −0.012276 吻合实测 −0.012262）。"""
    w = w if w is not None else h
    b = L - a
    I = w * h ** 3 / 12.0
    A_s = w * h / SHEAR_FACTOR_RECT
    G = shear_stiffness(E, nu)
    return P * a ** 2 * b ** 2 / (3.0 * E * I * L) + P * a * b / (L * G * A_s)


def shaft_twist(T: float, L: float, d: float, E: float, nu: float) -> float:
    """圆轴扭转角（弧度）：θ = TL/(GJ)，J = πd⁴/32。"""
    G = shear_stiffness(E, nu)
    J = math.pi * d ** 4 / 32.0
    return T * L / (G * J)


def uniaxial_U1(sigma: float, Lx: float, E: float) -> float:
    """单向均匀拉伸轴向位移：U = σLx/E（CPS4R 单元级精确）。"""
    return sigma * Lx / E


def uniaxial_U2_contraction(sigma: float, Ly: float, E: float, nu: float) -> float:
    """Poisson 横缩：U2 = −ν·σ·Ly/E（M1-S2 验证 −1.4286e-3）。"""
    return -nu * sigma * Ly / E

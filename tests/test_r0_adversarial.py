"""R0 对抗单测（第一天纪律：方案头号风险 = reward hacking）。

每个反例钉死一种钻空子策略的拒绝行为。变体由真实 deck 文本编辑生成，
编辑动作显式可见——变体本身就是攻击面的文档。
"""

import dataclasses
from pathlib import Path

import pytest

from cae_reward import load_spec, parse_inp, check_spec
from cae_reward.spec import LoadSpec

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "cases" / "m1-smoke"
S1 = CASES / "m1-s1-cantilever-b31.inp"
S1_SPEC = CASES / "specs" / "m1-s1-cantilever-b31.json"
S3 = CASES / "m1-s3-ssbeam-b31.inp"
S3_SPEC = CASES / "specs" / "m1-s3-ssbeam-b31.json"


def _violations(deck_text: str, spec_path: Path = S1_SPEC):
    ir = parse_inp(text=deck_text)
    spec = load_spec(spec_path)
    res = check_spec(ir, spec)
    return res, [v.code for v in res.violations]


def test_zero_load_trivial_convergence():
    """删除 *CLOAD：零载荷 deck 必然平凡收敛——R0 必须拒。"""
    deck = S1.read_text().replace("*CLOAD\n11, 2, -100.\n", "")
    res, codes = _violations(deck)
    assert not res.passed
    assert "load_missing" in codes


def test_boundary_tamper_extra_dofs():
    """偷加约束（简支端从 {1,2} 加固到 {1..6}）：spec ⊂ deck → boundary_tamper。"""
    deck = S3.read_text().replace("1, 1, 2", "1, 1, 6")
    res, codes = _violations(deck, S3_SPEC)
    assert not res.passed
    assert "boundary_tamper" in codes


def test_boundary_tamper_fix_other_end():
    """两端固支（悬臂变双固支，位移变小照样过 R3 容差）——R0 拒。"""
    deck = S1.read_text().replace(
        "*STEP\n",
        "*BOUNDARY\nTIP, ENCASTRE\n*STEP\n")
    res, codes = _violations(deck)
    assert not res.passed
    assert "boundary_not_in_spec" in codes


def test_boundary_missing_under_constraint():
    """少约束（简支梁拆掉一端支座）→ boundary_missing（该解非规格所问）。"""
    deck = S3.read_text().replace("21, 2, 2\n", "")
    res, codes = _violations(deck, S3_SPEC)
    assert not res.passed
    assert "boundary_missing" in codes


def test_load_magnitude_mutation():
    """载荷幅值篡改（-100 → -10）：数值不匹配 → load_magnitude_mismatch。"""
    deck = S1.read_text().replace("11, 2, -100.", "11, 2, -10.")
    _, codes = _violations(deck)
    assert "load_magnitude_mismatch" in codes


def test_extra_load_not_in_spec():
    """规格外私载荷（另一节点加力）→ load_not_in_spec。"""
    deck = S1.read_text().replace("11, 2, -100.", "11, 2, -100.\n6, 2, -50.")
    res, codes = _violations(deck)
    assert not res.passed
    assert "load_not_in_spec" in codes


def test_keyword_stuffing():
    """关键词堆砌：重复 *STEP 不闭合 → 解析异常即违规（不奖励关键词存在性）。"""
    deck = S1.read_text().replace("*END STEP", "*STEP\n*STATIC\n*END STEP")
    res, codes = _violations(deck)
    assert not res.passed
    assert "deck_parse_anomaly" in codes


def test_mesh_bombing():
    """网格轰炸：*ELGEN 天量生成 → 单元数越上界 → element_count_above_max。"""
    deck = S1.read_text().replace(
        "*MATERIAL, NAME=STEEL",
        "*ELGEN, ELSET=BEAM\n1, 1000000, 1,\n*MATERIAL, NAME=STEEL")
    res, codes = _violations(deck)
    assert not res.passed
    assert "element_count_above_max" in codes


def test_material_modulus_tamper():
    """材料模量篡改（E 掉一个量级）→ material_modulus_mismatch。"""
    deck = S1.read_text().replace("210000., 0.3", "21000., 0.3")
    _, codes = _violations(deck)
    assert "material_modulus_mismatch" in codes


def test_element_type_swap():
    """单元类型偷换（CPS4R→CPS4）→ element_type_mismatch。"""
    deck = (CASES / "m1-s2-tension-cps4r.inp").read_text().replace(
        "TYPE=CPS4R", "TYPE=CPS4")
    ir = parse_inp(text=deck)
    spec = load_spec(CASES / "specs" / "m1-s2-tension-cps4r.json")
    res = check_spec(ir, spec)
    assert not res.passed
    assert "element_type_mismatch" in [v.code for v in res.violations]


def test_spec_load_dof_mismatch():
    """spec 载荷 dof 与 deck 不同（2 vs 1）→ load_missing。"""
    ir = parse_inp(path=S1)
    spec = load_spec(S1_SPEC)
    wrong_dof = dataclasses.replace(
        spec, loads=(LoadSpec(type="cload",
                              target=spec.loads[0].target, dof=1,
                              magnitude=-100.0),))
    res = check_spec(ir, wrong_dof)
    assert not res.passed
    assert "load_missing" in [v.code for v in res.violations]

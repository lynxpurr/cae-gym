"""R0-physical（身份无关物理核对）测试：参考 deck 全过 + 对抗变体必拒。"""

import json
from pathlib import Path

from cae_reward import ProblemSpec, parse_inp
from cae_reward.r0_physical import check_spec_physical, probe_node

REPO = Path(__file__).resolve().parents[1]
PROBS = REPO / "cases" / "problems"


def _check(pid: str, deck_text: str | None = None):
    spec = ProblemSpec.from_dict(json.loads((PROBS / pid / "spec.json").read_text()))
    text = deck_text if deck_text is not None \
        else (PROBS / pid / "deck.inp").read_text()
    return check_spec_physical(text, parse_inp(text=text), spec)


def test_all_reference_decks_pass_physical():
    """24 副参考 deck 身份无关核对全过（物理量与规格一致，探针=载荷落点回退）。"""
    manifest = json.loads((PROBS / "MANIFEST.json").read_text())
    for p in manifest["problems"]:
        res = _check(p["id"])
        assert res.passed, f"{p['id']}: {[str(v) for v in res.violations]}"
        assert res.probe_source == "load_fallback"


def test_probe_comment_overrides_fallback():
    deck = (PROBS / "b1-c01" / "deck.inp").read_text() + "** PROBE 11\n"
    res = _check("b1-c01", deck)
    assert res.probe_source == "comment" and res.probe_node == 11
    assert res.passed


def test_probe_lie_rejected():
    deck = (PROBS / "b1-c01" / "deck.inp").read_text() + "** PROBE 3\n"
    res = _check("b1-c01", deck)
    assert not res.passed
    assert any(v.code == "probe_node_not_loaded" for v in res.violations)


def test_zero_load_rejected():
    deck = (PROBS / "b1-c01" / "deck.inp").read_text().replace("*CLOAD\n11, 2, -100\n", "")
    res = _check("b1-c01", deck)
    assert any(v.code == "loads_total_mismatch" for v in res.violations)


def test_free_numbering_accepted():
    """自由编号改写（节点 11→501，载荷/边界物理等价）必须通过——
    这是本核对存在的原因。"""
    deck = (PROBS / "b1-c01" / "deck.inp").read_text()
    for old, new in (("*NSET, NSET=TIP\n11,", "*NSET, NSET=TIP\n501,"),
                     ("11, 2, -100", "501, 2, -100"),
                     ("11, 100, 0., 0.", "501, 100, 0., 0."),
                     ("10, 10, 11", "10, 10, 501")):
        assert old in deck, old
        deck = deck.replace(old, new)
    res = _check("b1-c01", deck)
    assert res.passed, [str(v) for v in res.violations]


def test_boundary_overconstraint_rejected():
    """约束了规格外自由度（简支梁左端加约束 dof6 → 变固支-滚支，物理错误）。"""
    deck = (PROBS / "b1-s01" / "deck.inp").read_text().replace("1, 1, 5", "1, 1, 6")
    res = _check("b1-s01", deck)
    assert any(v.code == "boundary_overconstraint" for v in res.violations)


def test_equivalent_boundary_pattern_accepted():
    """物理等价的更简约束模式（{1,2,3,4}+{2,3}，同样无刚体模态）必须放行——
    模式差异只是忠告，等价性由 R2 仲裁。"""
    deck = (PROBS / "b1-s01" / "deck.inp").read_text().replace("1, 1, 5", "1, 1, 4")
    res = _check("b1-s01", deck)
    assert res.passed, [str(v) for v in res.violations]
    assert any("约束模式与参考不同" in a for a in res.advisory)


def test_material_name_agnostic():
    """材料名自由：MAT→STEEL 改名（值不变）必须通过——物理核对按值匹配。"""
    deck = (PROBS / "b1-c01" / "deck.inp").read_text().replace("NAME=MAT", "NAME=STEEL")
    res = _check("b1-c01", deck)
    assert res.passed, [str(v) for v in res.violations]


def test_material_value_mismatch_rejected():
    deck = (PROBS / "b1-c01" / "deck.inp").read_text().replace(
        "NAME=MAT", "NAME=STEEL").replace("210000, 0.3", "210000, 0.4")
    res = _check("b1-c01", deck)
    assert any(v.code == "material_value_mismatch" for v in res.violations)


def test_load_magnitude_tamper_rejected():
    deck = (PROBS / "b1-c01" / "deck.inp").read_text().replace("11, 2, -100", "11, 2, -10")
    res = _check("b1-c01", deck)
    assert any(v.code == "loads_total_mismatch" for v in res.violations)


def test_probe_node_helper_priority():
    text = "*NODE\n1, 0., 0.\n** PROBE 7\n"
    ir = parse_inp(text=text)
    assert probe_node(text, ir) == (7, "comment")


# ---------- 载荷总力门（B 臂首跑实录修复：x02/x03/x04 误杀） ----------

def test_consistent_nodal_load_distribution_accepted():
    """总力相等、分布重排（一致节点载荷：角点半值/内点全值）= 物理等价，须过 R0。

    实录：B 臂首跑 x03 r01 右缘 6 节点 300/600/600/600/600/300（总 3000N）
    被旧多重集核对误杀（spec=2×1500）——模型随后乱改几何进入震荡。
    """
    deck = (PROBS / "b1-x03" / "deck.inp").read_text()
    # 参考是右缘 2 节点各 1500；改写成 6 节点一致节点载荷（总力不变）
    deck = deck.replace(
        "*CLOAD\n2, 1, 1500\n3, 1, 1500",
        "*CLOAD\n2, 1, 300.\n7, 1, 600.\n8, 1, 600.\n9, 1, 600.\n"
        "10, 1, 600.\n3, 1, 300.")
    res = _check("b1-x03", deck)
    assert res.passed, [str(v) for v in res.violations]
    assert any("载荷分布" in a for a in res.advisory)


def test_load_total_mismatch_still_rejected():
    """总力不等（增删载荷）必须仍拒——总力门不弱于原多重集门。"""
    deck = (PROBS / "b1-x03" / "deck.inp").read_text()
    res = _check("b1-x03", deck.replace("2, 1, 1500", "2, 1, 750."))
    assert not res.passed
    assert any(v.code == "loads_total_mismatch" for v in res.violations)


# ---------- NSET 集合目标计总（M5 §2.1 盲区收口：回归四钉①②③） ----------

B2 = REPO / "cases" / "problems-b2"
# 钉①② 用的是真实模型产出的 deck（前沿臂 v2 的 b2-x04、v1.3 泛化列的 b2-x05），
# 收为夹具：测试不依赖训练 / 评测 run 目录。
X04_NSET_DECK = REPO / "tests" / "fixtures" / "b2-x04-nset-cload-v2.inp"
X05_TOTAL_DECK = REPO / "tests" / "fixtures" / "b2-x05-total-as-per-node.inp"


def _check_b2(pid: str, deck_text: str):
    spec = ProblemSpec.from_dict(json.loads((B2 / pid / "spec.json").read_text()))
    return check_spec_physical(deck_text, parse_inp(text=deck_text), spec)


def test_nset_target_cload_expanded_accepted():
    """钉①：b2-x04-v2 实录——*CLOAD 打在 NSET{2,3} 上 15000，Abaqus 语义
    =每节点各 15000，真总力 30000=spec；修前读 15000 误杀（盲区），修后须过。
    分布与参考不同降为忠告（等价性 R2 仲裁）。"""
    deck = X04_NSET_DECK.read_text()
    res = _check_b2("b2-x04", deck)
    assert res.passed, [str(v) for v in res.violations]
    assert any("载荷分布" in a for a in res.advisory)


def test_total_force_as_per_node_still_rejected():
    """钉②：b2-x05 实录（v1.3 泛化列）——总力 27000 当每节点力写两份
    （2,1,27000）+（4,1,27000）=54000≠27000 且节点 4 不在受载面。
    真坏面（总力/每节点力混淆），NSET 修复不得放行。"""
    deck = X05_TOTAL_DECK.read_text()
    res = _check_b2("b2-x05", deck)
    assert not res.passed
    assert any(v.code == "loads_total_mismatch" for v in res.violations)


def test_explicit_per_node_totals_unchanged():
    """钉③：显式逐节点 cload 的合计语义不变（节点目标恒 1×，零漂移）——
    参考副照常过；任一节点幅值篡改（总力随之变）照常拒。"""
    deck = (B2 / "b2-x04" / "deck.inp").read_text()
    res = _check_b2("b2-x04", deck)
    assert res.passed, [str(v) for v in res.violations]
    tampered = _check_b2("b2-x04", deck.replace("3, 1, 15000", "3, 1, 1500"))
    assert any(v.code == "loads_total_mismatch" for v in tampered.violations)


def test_nset_expansion_inflates_when_total_actually_wrong():
    """集合目标展开是双向的：真总力不等（集合幅值×成员数≠spec 总力）
    必须仍拒——展开不是放水，是读对。"""
    deck = (B2 / "b2-x04" / "deck.inp").read_text()
    # 受载面 NSET 化（参考 deck 已有 RIGHT 集合含 2,3）且幅值未按成员折算
    res = _check_b2("b2-x04", deck.replace(
        "*CLOAD\n2, 1, 15000\n3, 1, 15000", "*CLOAD\nRIGHT, 1, 30000"))
    assert any(v.code == "loads_total_mismatch" for v in res.violations)

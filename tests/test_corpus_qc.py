"""corpus.qc 结构质控：教师信号硬底线 + 解析器盲区降 advisory（R1 才是语法门）。"""

from __future__ import annotations

from pathlib import Path

from corpus.extract import TutorialCase, extract_tutorial_cases
from corpus.qc import structural_qc
from corpus.sft import sft_record, split_of

FIXTURE = Path(__file__).parent / "fixtures" / "corpus" / "mini-corpus.txt"
CASES = {c.cid: c for c in extract_tutorial_cases(FIXTURE.read_text(encoding="utf-8"))}

GOOD = CASES["tut-001"]


def _variant(deck: str, **kw) -> TutorialCase:
    attrs = {**GOOD.__dict__, "deck": deck, **kw}
    return TutorialCase(**attrs)


def test_good_deck_passes_with_stats():
    rep = structural_qc(GOOD)
    assert rep.passed and not rep.hard_fails
    assert rep.stats["elements"] == 1
    assert rep.stats["element_types"] == ["B31"]
    assert rep.stats["procedures"] == ["STATIC"]
    assert rep.stats["load_kinds"] == ["cload"]


def test_unclosed_step_hard_fails_and_endstep_alias_closes():
    rep = structural_qc(_variant(GOOD.deck.replace("*END STEP", "")))
    assert not rep.passed and "step_not_closed" in rep.hard_fails
    # *ENDSTEP（无空格拼写，教程语料实录）等价闭合
    rep2 = structural_qc(_variant(GOOD.deck.replace("*END STEP", "*ENDSTEP")))
    assert rep2.passed and "step_not_closed" not in rep2.hard_fails


def test_missing_material_is_advisory_not_hard():
    deck = GOOD.deck.replace("*MATERIAL, NAME=STEEL\n*ELASTIC\n 210000.0, 0.3\n", "")
    rep = structural_qc(_variant(deck))
    assert rep.passed                      # *BEAM GENERAL SECTION 类习语合法无材料块
    assert "no_material" in rep.advisories


def test_no_boundary_is_advisory_not_hard():
    rep = structural_qc(_variant(GOOD.deck.replace("*BOUNDARY\n 1, 1, 6\n", "")))
    assert rep.passed and "no_boundary" in rep.advisories


def test_static_without_loads_advisory_dsload_and_displacement_counted():
    bare = _variant(GOOD.deck.replace("*CLOAD\n 2, 2, -100.0\n", ""))
    rep = structural_qc(bare)
    assert rep.passed and "no_loads_detected" in rep.advisories
    # *DSLOAD 面分布载荷算加载
    ds = GOOD.deck.replace("*CLOAD\n 2, 2, -100.0\n", "*DSLOAD\n SURF, P, -0.5\n")
    rep_ds = structural_qc(_variant(ds))
    assert "no_loads_detected" not in rep_ds.advisories
    assert rep_ds.stats["load_kinds"] == ["dsload"]
    # 非零边界幅值 = 位移驱动加载
    dp = GOOD.deck.replace("*CLOAD\n 2, 2, -100.0\n", "").replace(
        "*BOUNDARY\n 1, 1, 6", "*BOUNDARY\n 1, 1, 1, 2.0")
    rep_dp = structural_qc(_variant(dp))
    assert "no_loads_detected" not in rep_dp.advisories
    assert rep_dp.stats["displacement_driven"] is True
    # 模态步（*FREQUENCY）合法无外载
    rep_m = structural_qc(CASES["tut-003"])
    assert rep_m.passed
    assert rep_m.stats["procedures"] == ["FREQUENCY"]


def test_empty_description_hard_fails_and_garbage_deck_widened():
    rep = structural_qc(_variant(GOOD.deck, description="  "))
    assert not rep.passed and "empty_description" in rep.hard_fails
    # 垃圾 deck：解析器全函数不抛（坏行进 anomalies），结构底线硬败兜底
    rep2 = structural_qc(_variant("*NODE\nzzz\n"))
    assert not rep2.passed
    assert {"no_step", "no_elements"} <= set(rep2.hard_fails)


def test_split_deterministic_and_records_shape():
    assert split_of("tut-001") == split_of("tut-001")
    rec = sft_record(GOOD)
    assert [m["role"] for m in rec["messages"]] == ["user", "assistant"]
    assert rec["messages"][0]["content"] == GOOD.description
    assert rec["messages"][1]["content"] == GOOD.deck
    assert rec["split"] == split_of("tut-001")

"""corpus.extract 教程语料抽取：结构变体（含块 89 畸形标签）与 fail-loud。"""

from __future__ import annotations

from pathlib import Path

import pytest

from corpus.extract import extract_tutorial_cases

FIXTURE = Path(__file__).parent / "fixtures" / "corpus" / "mini-corpus.txt"


def test_mini_corpus_extracts_three_cases():
    cases = extract_tutorial_cases(FIXTURE.read_text(encoding="utf-8"))
    assert len(cases) == 3
    assert [c.cid for c in cases] == ["tut-001", "tut-002", "tut-003"]
    assert cases[0].name == "Cantilever Beam Tip Load Bench"
    assert cases[0].domain == "staticstressdisplacementanalysis_bending"
    assert cases[0].category == "beam_under_flexural_loading"
    assert cases[0].material == "metal"


def test_malformed_description_tag_recovered_with_advisory():
    cases = extract_tutorial_cases(FIXTURE.read_text(encoding="utf-8"))
    c = cases[1]
    assert "malformed_description_tag" in c.advisories
    # 文字本体完整恢复（不以畸形标签丢例）
    assert "annular plate" in c.description
    assert c.deck.startswith("*HEADING")


def test_wellformed_case_has_no_advisories():
    cases = extract_tutorial_cases(FIXTURE.read_text(encoding="utf-8"))
    assert cases[0].advisories == ()
    assert cases[2].advisories == ()


def test_missing_case_end_fails_loud():
    text = FIXTURE.read_text(encoding="utf-8").replace("</case_end>", "")
    with pytest.raises(ValueError, match="case_end"):
        extract_tutorial_cases(text)


def test_missing_index_field_fails_loud():
    text = FIXTURE.read_text(encoding="utf-8").replace("case material: metal\n", "")
    with pytest.raises(ValueError, match="缺字段"):
        extract_tutorial_cases(text)


def test_empty_input_file_fails_loud():
    text = FIXTURE.read_text(encoding="utf-8")
    # 抽掉第一块的 deck 正文（input_file 段置空）
    bad = text.replace("""<input_file>
*HEADING
CANTILEVER BENCH""", "<input_file>\n</input_file>\n*HEADING\nCANTILEVER BENCH")
    with pytest.raises(ValueError, match="input_file 为空|无法定位"):
        extract_tutorial_cases(bad)

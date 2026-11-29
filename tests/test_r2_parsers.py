"""R2 解析器：.sta 自述 + .dat 节点表（真实 M1 产物夹具）。

两条实证规格在此钉死：
1. 间隔字符表头（N O D E   O U T P U T）可识别；
2. "THE FOLLOWING TABLE…" 说明行不打断解析（按行首节点号宽松匹配）。
"""

from pathlib import Path

import pytest

from cae_reward import load_spec, parse_dat_node_tables, parse_sta, r2_verdict

FIX = Path(__file__).resolve().parent / "fixtures"
REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "cases" / "m1-smoke"


def test_sta_completed():
    sta = parse_sta((FIX / "m1-s1-cantilever-b31.sta").read_text())
    assert sta.completed and not sta.aborted


def test_sta_not_completed():
    sta = parse_sta("SUMMARY OF JOB INFORMATION:\n THE ANALYSIS HAS NOT BEEN COMPLETED\n")
    assert not sta.completed and sta.aborted


def test_sta_aborted():
    sta = parse_sta(" THE ANALYSIS HAS BEEN ABORTED DUE TO ERRORS\n")
    assert not sta.completed and sta.aborted


def test_dat_s1_single_node_table():
    """S1：TIP 集合说明行 + 单节点行 + MAXIMUM/MINIMUM/AT NODE 干扰行。"""
    tables = parse_dat_node_tables(
        (FIX / "m1-s1-cantilever-b31.nodetab.dat").read_text())
    assert 11 in tables
    assert tables[11]["U2"] == pytest.approx(-0.19182073, rel=1e-9)
    assert tables[11]["U1"] == pytest.approx(3.9614256e-19, rel=1e-6, abs=1e-30)
    assert tables[11]["UR3"] == pytest.approx(-2.8571429e-03, rel=1e-6)


def test_dat_s2_multi_node_table():
    """S2：两节点两行值——多行表按行首节点号各自归位。"""
    tables = parse_dat_node_tables(
        (FIX / "m1-s2-tension-cps4r.nodetab.dat").read_text())
    assert tables[2]["U1"] == pytest.approx(4.7619048e-03, rel=1e-9)
    assert tables[2]["U2"] == pytest.approx(0.0, abs=1e-12)
    assert tables[3]["U1"] == pytest.approx(4.7619048e-03, rel=1e-9)
    assert tables[3]["U2"] == pytest.approx(-1.4285714e-03, rel=1e-9)


def test_r2_verdict_full_pass(tmp_path):
    odb = tmp_path / "job.odb"
    odb.write_bytes(b"fake-odb-content")
    sta_text = (FIX / "m1-s1-cantilever-b31.sta").read_text()
    dat_text = (FIX / "m1-s1-cantilever-b31.nodetab.dat").read_text()
    spec = load_spec(CASES / "specs" / "m1-s1-cantilever-b31.json")
    res = r2_verdict(odb, sta_text, dat_text, spec.outputs)
    assert res.passed, res.failures
    # 符号口径：rel = (got-expect)/|expect|*100，位移比解析真值更负 → 负号
    rel = res.values["U2@N11"]["rel_err_pct"]
    assert abs(abs(rel) - 0.706) < 0.05   # |rel| ≈ 0.71%，与 M1 报告 +0.69% 同源


def test_r2_missing_odb_fails(tmp_path):
    sta_text = (FIX / "m1-s1-cantilever-b31.sta").read_text()
    dat_text = (FIX / "m1-s1-cantilever-b31.nodetab.dat").read_text()
    spec = load_spec(CASES / "specs" / "m1-s1-cantilever-b31.json")
    res = r2_verdict(tmp_path / "nope.odb", sta_text, dat_text, spec.outputs)
    assert not res.passed
    assert any(".odb" in f for f in res.failures)


def test_r2_out_of_tolerance_fails(tmp_path):
    odb = tmp_path / "job.odb"
    odb.write_bytes(b"x")
    sta_text = (FIX / "m1-s1-cantilever-b31.sta").read_text()
    dat_text = (FIX / "m1-s1-cantilever-b31.nodetab.dat").read_text()
    spec = load_spec(CASES / "specs" / "m1-s1-cantilever-b31.json")
    # 真值收紧到 0.1%：实测 +0.71% 必须被判出容差
    strict = list(spec.outputs)
    strict[0] = type(strict[0])(field=strict[0].field, node=strict[0].node,
                                expect=strict[0].expect, tolerance_pct=0.1)
    res = r2_verdict(odb, sta_text, dat_text, strict)
    assert not res.passed
    assert any("tol" in f for f in res.failures)


def test_r2_missing_output_fails(tmp_path):
    odb = tmp_path / "job.odb"
    odb.write_bytes(b"x")
    sta_text = (FIX / "m1-s1-cantilever-b31.sta").read_text()
    spec = load_spec(CASES / "specs" / "m1-s1-cantilever-b31.json")
    res = r2_verdict(odb, sta_text, "N O D E   O U T P U T\n(空表)", spec.outputs)
    assert not res.passed
    assert any("输出缺失" in f for f in res.failures)

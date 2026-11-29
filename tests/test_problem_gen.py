"""problem_gen v0 测试：R0 全批自洽 + 解析锚点对表 M1 + 确定性 + 切分稳定。"""

import json
from pathlib import Path

import pytest

from cae_reward import ProblemSpec, check_spec, parse_inp
from problem_gen import batch1, families
from problem_gen.analytic import cantilever_tip, ssbeam_under_load

REPO = Path(__file__).resolve().parents[1]
PROBS = REPO / "cases" / "problems"


def test_batch1_files_emitted_and_r0_consistent():
    manifest = json.loads((PROBS / "MANIFEST.json").read_text())
    assert manifest["counts"]["total"] == 24
    for p in manifest["problems"]:
        pdir = PROBS / p["id"]
        spec = ProblemSpec.from_dict(json.loads((pdir / "spec.json").read_text()))
        ir = parse_inp(path=pdir / "deck.inp")
        res = check_spec(ir, spec)
        assert res.passed, f"{p['id']}: {[str(v) for v in res.violations]}"
        assert p["split"] == batch1.split_of(p["id"])


def test_manifest_split_matches_rule_and_ratio():
    manifest = json.loads((PROBS / "MANIFEST.json").read_text())
    held = sum(1 for p in manifest["problems"] if p["split"] == "heldout")
    assert held == manifest["counts"]["heldout"]
    # 首批 24 题切 4 题（16.7%），随批次增长收敛到 20% 附近；规则确定性是硬要求
    assert manifest["counts"]["total"] == 24 and held == 4


@pytest.mark.parametrize("pid,expect_fn,tol", [
    # M1-S1 锚点：c01 = M1-S1 同参数（Timoshenko 修正 −0.19196）
    ("b1-c01", cantilever_tip(P=-100.0, L=100, h=10, E=210000.0, nu=0.3), 1e-9),
    # M1-S3 锚点：s01 中载（修正 −0.012276）
    ("b1-s01", ssbeam_under_load(P=-100.0, L=100, a=50, h=10, E=210000.0, nu=0.3), 1e-9),
])
def test_m1_anchors_reproduced(pid, expect_fn, tol):
    spec = json.loads((PROBS / pid / "spec.json").read_text())
    assert spec["outputs"][0]["expect"] == pytest.approx(expect_fn, rel=tol)


def test_anchor_values_match_m1_report():
    """c01/s01 的解析值必须落在 M1 报告的修正值附近（−0.19196 / −0.012276）。"""
    c01 = json.loads((PROBS / "b1-c01" / "spec.json").read_text())["outputs"][0]["expect"]
    s01 = json.loads((PROBS / "b1-s01" / "spec.json").read_text())["outputs"][0]["expect"]
    assert c01 == pytest.approx(-0.19196, abs=2e-5)
    assert s01 == pytest.approx(-0.012276, abs=2e-6)


def test_x01_poisson_output():
    x01 = json.loads((PROBS / "b1-x01" / "spec.json").read_text())["outputs"]
    assert x01[0]["expect"] == pytest.approx(4.7619e-3, rel=1e-4)     # M1-S2 U1
    assert x01[1]["expect"] == pytest.approx(-1.4286e-3, rel=1e-4)    # M1-S2 U2


def test_mesh_probe_c08_same_expect_as_c01():
    """c08 = c01 网格加密（10→20 单元）：解析期望必须相同（网格无关性探针）。"""
    c01 = json.loads((PROBS / "b1-c01" / "spec.json").read_text())
    c08 = json.loads((PROBS / "b1-c08" / "spec.json").read_text())
    assert c01["outputs"][0]["expect"] == c08["outputs"][0]["expect"]
    ir01 = parse_inp(path=PROBS / "b1-c01" / "deck.inp")
    ir08 = parse_inp(path=PROBS / "b1-c08" / "deck.inp")
    assert ir01.element_count == 10 and ir08.element_count == 20


def test_ssbeam_out_of_plane_constrained():
    """平面理想化守卫：简支族边界必须显式约束出面 dof 3/4/5。

    实证复盘（batch1 首验）：仅约束 dof 1/2 时，非中载题（b1-s04）零主元中止，
    中载题带 3 条 NUMERICAL SINGULARITY 警告侥幸完成——deck 不得依赖求解器运气。
    """
    for pid in ("b1-s01", "b1-s04", "b1-s06"):
        spec = json.loads((PROBS / pid / "spec.json").read_text())
        left = next(b for b in spec["boundaries"] if b["target"]["node"] == 1)
        right = next(b for b in spec["boundaries"] if b["target"]["node"] != 1)
        assert set(left["dofs"]) >= {1, 2, 3, 4, 5}, pid
        assert 6 not in left["dofs"], f"{pid}: dof6(面内转动)误被约束"
        assert set(right["dofs"]) >= {2, 3}, pid


def test_determinism_build_all():
    a, b = batch1.build_all(), batch1.build_all()
    assert [x["spec"] for x in a] == [x["spec"] for x in b]
    assert [x["deck"] for x in a] == [x["deck"] for x in b]


def test_dof3_load_family():
    c07 = families.cantilever_b31("probe", L=150, h=12, E=210000.0, nu=0.3,
                                  P=100.0, dof=3)
    ir = parse_inp(text=c07["deck"])
    spec = ProblemSpec.from_dict(c07["spec"])
    assert spec.loads[0].dof == 3
    assert spec.outputs[0].field == "U3"
    assert check_spec(ir, spec).passed
    # expect 为正（+Z 载荷）
    assert spec.outputs[0].expect > 0

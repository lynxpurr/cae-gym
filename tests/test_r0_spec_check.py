"""R0 快乐路径：三副 deck 对照各自规格，必须全过、零违规。"""

import dataclasses
from pathlib import Path

import pytest

from cae_reward import load_spec, parse_inp, check_spec
from cae_reward.spec import LoadSpec, LoadTarget

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "cases" / "m1-smoke"

PAIRS = [
    ("m1-s1-cantilever-b31", "m1-s1-cantilever"),
    ("m1-s2-tension-cps4r", "m1-s2-tension"),
    ("m1-s3-ssbeam-b31", "m1-s3-ssbeam"),
]


@pytest.mark.parametrize("deck_stem,spec_id", PAIRS)
def test_deck_matches_spec(deck_stem, spec_id):
    ir = parse_inp(path=CASES / f"{deck_stem}.inp")
    spec = load_spec(CASES / "specs" / f"{deck_stem}.json")
    assert spec.id == spec_id
    res = check_spec(ir, spec)
    assert res.passed, [str(v) for v in res.violations]


def test_load_target_via_set_matches_node():
    """规格用集合落点、deck 用节点号（或反之）——语义等价必须命中。"""
    ir = parse_inp(path=CASES / "m1-s1-cantilever-b31.inp")
    spec = load_spec(CASES / "specs" / "m1-s1-cantilever-b31.json")
    spec_via_set = dataclasses.replace(
        spec, loads=(LoadSpec(type="cload", target=LoadTarget(set="TIP"), dof=2,
                              magnitude=-100.0),))
    res = check_spec(ir, spec_via_set)
    assert res.passed, [str(v) for v in res.violations]

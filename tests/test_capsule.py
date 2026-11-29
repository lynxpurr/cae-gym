"""episode 胶囊：指纹确定性 + fail-closed 缓存（防"改载荷后吃旧 deck 缓存"）。"""

import json

from cae_reward import capsule_id, load_spec, provenance, ResultCache
from cae_reward.capsule import deck_sha256, spec_sha256

CASES = __import__("pathlib").Path(__file__).resolve().parents[1] / "cases" / "m1-smoke"


def _spec_dict():
    return json.loads((CASES / "specs" / "m1-s1-cantilever-b31.json").read_text())


def _deck_bytes():
    return (CASES / "m1-s1-cantilever-b31.inp").read_bytes()


_ENV = {"host": "t", "system": "t", "abaqus": "2024-RELr426"}


def test_capsule_id_deterministic():
    a = capsule_id(_spec_dict(), _deck_bytes(), _ENV)
    b = capsule_id(_spec_dict(), _deck_bytes(), _ENV)
    assert a == b and len(a) == 64


def test_load_mutation_changes_id():
    """实录事故重演：100N → 900N，胶囊必须换 id（旧缓存不可能命中）。"""
    d = _spec_dict()
    old = capsule_id(d, _deck_bytes(), _ENV)
    d["loads"][0]["magnitude"] = -900.0
    new = capsule_id(d, _deck_bytes(), _ENV)
    assert old != new


def test_deck_mutation_changes_id():
    d = _spec_dict()
    deck = _deck_bytes()
    old = capsule_id(d, deck, _ENV)
    assert capsule_id(d, deck.replace(b"-100.", b"-900."), _ENV) != old


def test_env_mutation_changes_id():
    d = _spec_dict()
    deck = _deck_bytes()
    assert capsule_id(d, deck, _ENV) != capsule_id(d, deck, {**_ENV, "abaqus": "other"})


def test_spec_object_and_dict_same_id():
    spec = load_spec(CASES / "specs" / "m1-s1-cantilever-b31.json")
    assert capsule_id(spec, _deck_bytes(), _ENV) == capsule_id(_spec_dict(), _deck_bytes(), _ENV)


def test_provenance_roundtrip_fields():
    p = provenance(_spec_dict(), _deck_bytes(), _ENV, extra={"job": "m1-s1"})
    assert p["capsule_id"] == capsule_id(_spec_dict(), _deck_bytes(), _ENV)
    assert p["deck_sha256"] == deck_sha256(_deck_bytes())
    assert p["spec_sha256"] == spec_sha256(_spec_dict())
    assert p["extra"] == {"job": "m1-s1"}


def test_cache_roundtrip(tmp_path):
    cache = ResultCache(tmp_path)
    d, deck = _spec_dict(), _deck_bytes()
    cid = capsule_id(d, deck, _ENV)
    cache.put(cid, {"verdict": "PASS", "u2": -0.19182,
                    "deck_sha256": deck_sha256(deck), "spec_sha256": spec_sha256(d)})
    rec = cache.get(cid, deck_sha256=deck_sha256(deck), spec_sha256=spec_sha256(d))
    assert rec is not None and rec["verdict"] == "PASS"


def test_cache_new_id_after_mutation_is_miss(tmp_path):
    """改载荷 → 新胶囊 id → 旧记录天然不可达（结构性防旧 deck）。"""
    cache = ResultCache(tmp_path)
    d, deck = _spec_dict(), _deck_bytes()
    old_id = capsule_id(d, deck, _ENV)
    cache.put(old_id, {"verdict": "PASS"})
    d["loads"][0]["magnitude"] = -900.0
    new_id = capsule_id(d, deck, _ENV)
    assert new_id != old_id
    assert cache.get(new_id, deck_sha256=deck_sha256(deck),
                     spec_sha256=spec_sha256(d)) is None


def test_cache_failclosed_on_sha_mismatch(tmp_path):
    """belt-and-suspenders：id 相同但记录内 sha 对不上 → 拒用并计数。"""
    cache = ResultCache(tmp_path)
    d, deck = _spec_dict(), _deck_bytes()
    cid = capsule_id(d, deck, _ENV)
    cache.put(cid, {"verdict": "PASS", "deck_sha256": "0" * 64,
                    "spec_sha256": spec_sha256(d)})
    assert cache.get(cid, deck_sha256=deck_sha256(deck),
                     spec_sha256=spec_sha256(d)) is None
    assert cache.stale_rejects == 1

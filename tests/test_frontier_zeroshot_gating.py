"""A 臂单轮脚本（scripts/run_frontier_zeroshot.py）：只把"本次运行写出的 deck"当作本次产物。

模型调用失败、没有写出新 deck 时，目录里可能留着上一轮或仓里自带的 deck。此前的脚本按"文件存不存在"判断，
会把旧 deck 送去求解（烧 license），摘要也会多计。这里用假的模型调用把两条路径都钉住：不联网、不调 Abaqus。
"""
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PID = "b1-c01"


def _load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    spec = importlib.util.spec_from_file_location(
        "run_frontier_zeroshot", REPO / "scripts" / "run_frontier_zeroshot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # 产物改写到临时目录：不碰仓里的 m4-frontier/
    monkeypatch.setattr(mod, "WORK", tmp_path / "work")
    return mod


def _api_down(*args, **kwargs):
    raise RuntimeError("API 3 连败: 模型不可达（测试替身）")


def _responding(content: str):
    def fake_call(*args, **kwargs):
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    return fake_call


def test_api_failure_writes_no_deck(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch)
    monkeypatch.setattr(mod, "call_glm", _api_down)
    rec = mod.run_one(PID, "not-a-key")
    assert rec["stage"] == "api" and rec["ok"] is False
    assert not (mod.WORK / "decks" / f"{PID}.inp").exists()
    assert mod.deck_from_this_run(rec) is False


def test_stale_deck_in_directory_is_not_this_run(tmp_path, monkeypatch):
    """目录里事先留着一副上一轮的 deck：模型调用失败后它还在，但不能被算成本次产物。"""
    mod = _load(tmp_path, monkeypatch)
    stale = mod.WORK / "decks" / f"{PID}.inp"
    stale.parent.mkdir(parents=True)
    stale.write_text("*HEADING\nstale deck from an earlier run\n")
    monkeypatch.setattr(mod, "call_glm", _api_down)
    rec = mod.run_one(PID, "not-a-key")
    assert stale.exists()
    assert mod.deck_from_this_run(rec) is False
    # 摘要 decks_extracted 的数法：这一轮是 0
    assert sum(1 for r in [rec] if mod.deck_from_this_run(r)) == 0


def test_deck_written_by_this_run_counts(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch)
    deck = (REPO / "cases" / "problems" / PID / "deck.inp").read_text()
    monkeypatch.setattr(mod, "call_glm", _responding("```inp\n" + deck + "```\n"))
    rec = mod.run_one(PID, "not-a-key")
    assert rec["stage"] == "r0"
    assert (mod.WORK / "decks" / f"{PID}.inp").exists()
    assert mod.deck_from_this_run(rec) is True


def test_response_without_deck_block_is_not_this_run(tmp_path, monkeypatch):
    mod = _load(tmp_path, monkeypatch)
    monkeypatch.setattr(mod, "call_glm", _responding("抱歉，这次没有写出 deck。\n"))
    rec = mod.run_one(PID, "not-a-key")
    assert rec["stage"] == "extract"
    assert mod.deck_from_this_run(rec) is False


def test_runner_gates_on_the_record_not_on_the_file():
    """两处判断（第二段进不进、摘要怎么数）都走 deck_from_this_run，不再按文件存不存在。"""
    src = (REPO / "scripts" / "run_frontier_zeroshot.py").read_text()
    assert src.count("deck_from_this_run(r)") == 2
    assert "(WORK / \"decks\" / f\"{r['id']}.inp\").exists()" not in src

"""B 臂 runner（scripts/run_pipeline_episodes.py）零 license 测试。

注入 FakeBackend + 剧本策略走 run_one 全回路；真求解集成另有
test_gym_real.py（opt-in）。"""

import importlib.util
import json
from pathlib import Path

import pytest

from cae_gym import FakeBackend
from cae_reward import ProblemSpec

REPO = Path(__file__).resolve().parents[1]
PROBS = REPO / "cases" / "problems"

_spec = lambda: ProblemSpec.from_dict(  # noqa: E731
    json.loads((PROBS / "b1-c01" / "spec.json").read_text()))
_deck = lambda: (PROBS / "b1-c01" / "deck.inp").read_text()  # noqa: E731


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "run_pipeline_episodes", REPO / "scripts" / "run_pipeline_episodes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeGlm:
    """剧本策略：按序吐 deck；接口面对齐 GlmPolicy（calls/usage_total）。"""

    def __init__(self, decks: list[str]) -> None:
        self._decks = iter(decks)
        self.calls = 0
        self.usage_total = {"prompt_tokens": 10, "completion_tokens": 20}

    def __call__(self, obs: str) -> str:
        self.calls += 1
        return next(self._decks)


def test_run_one_two_round_script(tmp_path):
    """首轮幅值篡改（R0 拒，不烧 dc/solve）→ 次轮参考 deck（Fake 全过）。"""
    mod = _load_runner()
    bad = _deck().replace("11, 2, -100", "11, 2, -10")
    rec = mod.run_one(
        "b1-c01", max_rounds=5,
        make_policy=lambda: FakeGlm([bad, _deck()]),
        make_backend=lambda: FakeBackend(solve_ok_cases={"*CLOAD"}),
        work=tmp_path)

    assert rec["solved_round"] == 2 and rec["rounds_n"] == 2
    assert [r["stage"] for r in rec["rounds"]] == ["r0", "solve"]
    assert rec["license"] == {"dc": 1, "solve": 1}   # R0 拒的那轮不烧 license
    assert rec["reward"] == pytest.approx(0.9)
    assert rec["api_calls"] == 2
    d1 = tmp_path / "decks" / "b1-c01" / "r01.inp"
    d2 = tmp_path / "decks" / "b1-c01" / "r02.inp"
    assert d1.read_text() == bad and d2.read_text() == _deck()
    # 逐轮元数据含下一轮 obs 头（= 上一轮完整反馈的审计入口）
    assert "multiset" in rec["rounds"][1]["obs_head"] or \
           "rejected" in rec["rounds"][1]["obs_head"].lower()


def test_run_one_generation_error_alignment(tmp_path):
    """API 连败轮：generation 占位 deck，三列表对齐，episode 不中断。"""
    mod = _load_runner()

    class Boom:
        calls = 0
        usage_total = {"prompt_tokens": 1, "completion_tokens": 0}

        def __call__(self, obs):
            raise RuntimeError("api down")

    rec = mod.run_one("b1-c01", max_rounds=2,
                      make_policy=Boom, make_backend=lambda: FakeBackend(),
                      work=tmp_path)
    assert rec["solved_round"] is None
    assert [r["stage"] for r in rec["rounds"]] == ["generation", "generation"]
    assert len(rec["rounds"]) == rec["rounds_n"] == 2   # zip 未错位截断
    assert rec["license"] == {"dc": 0, "solve": 0}
    assert not (tmp_path / "decks" / "b1-c01").exists()  # 空 deck 不落盘


def test_main_refuses_without_optin(monkeypatch, capsys):
    mod = _load_runner()
    monkeypatch.delenv("CAE_REWARD_REAL_SOLVER", raising=False)
    monkeypatch.setattr("sys.argv", ["run_pipeline_episodes.py"])
    with pytest.raises(SystemExit, match="CAE_REWARD_REAL_SOLVER"):
        mod.main()

"""CaeDeckReward ORM 插件测试：零 license（FakeBackend 注入走同链）。

奖励阶梯（M5 §3 预注册）逐级钉死 + pid 契约/license 守卫/证据策略/
metrics 留档。插件在测试 venv 无 swift 时走 duck-typing stub（真基类
注册面在 .venv-swift 冒烟验证）。
"""

import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

from cae_gym import FakeBackend

REPO = Path(__file__).resolve().parents[1]
PROBS = REPO / "cases" / "problems"

_deck = lambda: (PROBS / "b1-c01" / "deck.inp").read_text()  # noqa: E731


def _load_plugin():
    spec = importlib.util.spec_from_file_location(
        "cae_orm", REPO / "plugins" / "cae_orm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reward(monkeypatch, tmp_path, backend, keep=None):
    monkeypatch.setenv("CAE_REWARD_REAL_SOLVER", "1")
    monkeypatch.setenv("CAE_ORM_EVIDENCE_DIR", str(tmp_path / "ev"))
    monkeypatch.setenv("CAE_ORM_METRICS", str(tmp_path / "metrics.jsonl"))
    mod = _load_plugin()

    class _R(mod.CaeDeckReward):
        def _make_backend(self):
            return backend

        if keep is not None:   # 确定性留档判定（替代派生种子抽样）
            def _keep_sample(self, step, pid, k, boundary):
                return boundary or keep

    return _R(), mod


def _run(reward, completions, pids, **kw):
    return asyncio.run(reward(completions, pid=pids, **kw))


# ---------- 奖励阶梯（预注册五级） ----------

def test_ladder_no_deck_zero(monkeypatch, tmp_path):
    r, _ = _reward(monkeypatch, tmp_path, FakeBackend())
    out = _run(r, ["抱歉，我无法生成该模型。"], ["b1-c01"])
    assert out == [0.0]


def test_ladder_r0_fail_zero(monkeypatch, tmp_path):
    r, _ = _reward(monkeypatch, tmp_path, FakeBackend())
    bad = _deck().replace("11, 2, -100", "11, 2, -10")   # 幅值篡改
    out = _run(r, [bad], ["b1-c01"])
    assert out == [0.0]


def test_ladder_dc_fail_02(monkeypatch, tmp_path):
    r, _ = _reward(monkeypatch, tmp_path, FakeBackend(dc_ok_cases={"__never__"}))
    out = _run(r, [_deck()], ["b1-c01"])
    assert out == [0.2]


def test_ladder_solve_fail_05(monkeypatch, tmp_path):
    r, _ = _reward(monkeypatch, tmp_path, FakeBackend(solve_ok_cases={"__never__"}))
    out = _run(r, [_deck()], ["b1-c01"])
    assert out == [0.5]


def test_ladder_full_pass_10(monkeypatch, tmp_path):
    r, _ = _reward(monkeypatch, tmp_path, FakeBackend(solve_ok_cases={"*CLOAD"}))
    out = _run(r, [_deck()], ["b1-c01"])
    assert out == [1.0]


def test_ladder_batch_mixed_and_order(monkeypatch, tmp_path):
    """混合批：返回值与 completions 顺序对齐（swift 张量填充依赖此契约）。"""
    r, _ = _reward(monkeypatch, tmp_path, FakeBackend(solve_ok_cases={"*CLOAD"}))
    comps = ["无 deck 文本", _deck().replace("11, 2, -100", "11, 2, -10"),
             _deck()]
    out = _run(r, comps, ["b1-c01"] * 3)
    assert out == [0.0, 0.0, 1.0]


# ---------- 契约与守卫 ----------

def test_pid_column_contract_enforced(monkeypatch, tmp_path):
    r, _ = _reward(monkeypatch, tmp_path, FakeBackend())
    with pytest.raises(ValueError, match="pid"):   # pid 列缺失（无 kwarg）
        asyncio.run(r([_deck()]))
    with pytest.raises(ValueError, match="不等长"):
        _run(r, [_deck(), _deck()], ["b1-c01"])  # 长度不一致


def test_license_guard(monkeypatch, tmp_path):
    r, _ = _reward(monkeypatch, tmp_path, FakeBackend())   # 先建（内部设守卫 env）
    monkeypatch.delenv("CAE_REWARD_REAL_SOLVER")           # 再撤=未启用形态
    with pytest.raises(RuntimeError, match="CAE_REWARD_REAL_SOLVER"):
        _run(r, [_deck()], ["b1-c01"])


def test_unknown_pid_rejected(monkeypatch, tmp_path):
    r, _ = _reward(monkeypatch, tmp_path, FakeBackend())
    # P2b 包裹后 RuntimeError 链 KeyError——fail-fast 语义不变
    with pytest.raises(RuntimeError, match="b9-z99"):
        _run(r, [_deck()], ["b9-z99"])


def test_b2_pid_resolved(monkeypatch, tmp_path):
    """problems-b2 题面可取（首轮 16 题含 b2-train 8）。FakeBackend 的
    .dat 是 b1-c01 形态，b2 spec 的 R2 必然不过——断言 0.5 即证明
    R0（b2 spec 载荷/边界核对）+dc 已过，pid 解析链通。"""
    r, _ = _reward(monkeypatch, tmp_path, FakeBackend(solve_ok_cases={"*CLOAD"}))
    deck = (REPO / "cases" / "problems-b2" / "b2-x01" / "deck.inp").read_text()
    out = _run(r, [deck], ["b2-x01"])
    assert out == [0.5]


# ---------- 证据策略与 metrics（§2.3/§5） ----------

def test_evidence_random_keep_and_boundary(monkeypatch, tmp_path):
    """非边界样本：random()<0.1 分支留档（注入确定性 rng=必 keep）；
    工件在 evidence/s<step>/<pid>-k/ 下（FakeBackend 契约=只落 gym.odb）。"""
    r, _ = _reward(monkeypatch, tmp_path,
                   FakeBackend(solve_ok_cases={"*CLOAD"}), keep=True)
    out = _run(r, [_deck()], ["b1-c01"])
    assert out == [1.0]
    odb = list((tmp_path / "ev").rglob("gym.odb"))
    assert odb, "rng=0.05<0.1 应留档"


def test_evidence_nonkeep_deleted(monkeypatch, tmp_path):
    """非留档样本：证据目录评分后删除（磁盘预算）。"""
    r, _ = _reward(monkeypatch, tmp_path,
                   FakeBackend(solve_ok_cases={"*CLOAD"}), keep=False)
    _run(r, [_deck()], ["b1-c01"])
    assert not list((tmp_path / "ev").rglob("gym.odb"))


def test_keep_decision_reproducible(monkeypatch, tmp_path):
    """P2a：留档决策按 (step,pid,k) 派生种子——同键重跑同决策、执行序无关。"""
    r, _ = _reward(monkeypatch, tmp_path, FakeBackend())
    import random as _random
    draws = {(0, "b1-c01", 0): _random.Random("0|b1-c01|0").random()}
    assert r._keep_sample(0, "b1-c01", 0, boundary=False) == \
        (draws[(0, "b1-c01", 0)] < 0.1)
    assert r._keep_sample(0, "b1-c01", 0, boundary=True) is True


def test_per_sample_exception_recorded_then_reraised(monkeypatch, tmp_path):
    """P2b：单样本评分异常→记异常行（断点现场）→re-raise（不喂 0.0 毒信号）。"""
    r, mod = _reward(monkeypatch, tmp_path, FakeBackend())

    def boom(completion, pid, evidence_dir):
        raise KeyError("spec exploded")

    r._score_one = boom
    with pytest.raises(RuntimeError, match="现场已记 orm-metrics"):
        _run(r, [_deck()], ["b1-c01"])
    lines = (tmp_path / "metrics.jsonl").read_text().strip().splitlines()
    err = json.loads(lines[-1])
    assert err["error"]["pid"] == "b1-c01" and "KeyError" in err["error"]["exc"]
    assert "boom" in err["error"]["tb_tail"]


def test_metrics_jsonl_written(monkeypatch, tmp_path):
    r, _ = _reward(monkeypatch, tmp_path, FakeBackend(solve_ok_cases={"*CLOAD"}))

    class _State:
        global_step = 7

    _run(r, [_deck(), "无 deck"], ["b1-c01", "b1-c01"],
         trainer_state=_State())
    lines = (tmp_path / "metrics.jsonl").read_text().strip().splitlines()
    rec = json.loads(lines[-1])
    assert rec["step"] == 7 and rec["n"] == 2
    assert rec["stage_hist"] == {"solve": 1, "no_deck": 1}
    assert rec["no_deck_rate"] == 0.5
    assert 0.0 <= rec["reward"]["p50"] <= 1.0

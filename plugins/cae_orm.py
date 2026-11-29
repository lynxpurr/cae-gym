"""CaeDeckReward —— swift GRPO 外部 ORM 插件（M5 §3 预注册，solver-in-the-loop）。

注册：--external_plugins plugins/cae_orm.py + --reward_funcs CaeDeckReward
契约：swift 侧 AsyncORM 子类；__call__(completions, pid, **kwargs) -> List[float]
（pid=数据集额外列，swift RowPreprocessor 按批透传，与 completions 等长）。

奖励阶梯（预注册：简单可审计；精度不另加分子——主增益在覆盖，防 rel_err 钻空）：
  0.0  无 deck（extract 失败/环）或 R0 败
  0.2  R0 过，datacheck 败
  0.5  datacheck 过，solve/R2 败
  1.0  solve+R2 过
阶梯=裁决链 stage 的直接映射，经 CaeEnv 走全链（与评测/episode 同一台秤）。

求解器并行：AsyncORM 整批一次 gather，内部 asyncio.Semaphore(WORKERS) +
asyncio.to_thread 阻塞调用——WORKERS 语义同 A 臂采集（默认 6，
CAE_ORM_WORKERS 可覆盖）。

证据留档（§2.3 磁盘预算预注册）：R0 过且未全过的边界样本必留 + 其余随机
10%（RNG 按 (step,pid,k) 派生——留档决策可复现，重跑重建同决策）；非留档样本评分后即删（先落盘后删=证据钩子在 CaeEnv 内部，
决策在评分后才有 boundary 语义）。全量留指标（orm-metrics.jsonl）不留
工件。逐样本异常包裹：捕获→记异常行入 metrics→
re-raise——fail-fast 语义保留（绝不以 0.0 毒化 RL 信号），断点现场
（pid/k/异常/栈尾）落盘可查。
license 守卫：CAE_REWARD_REAL_SOLVER=1 才启用（与 judge/episode 同约定）。
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# swift 只在 .venv-swift（两 venv 严禁互装）；duck-typing stub 让插件在
# 测试 venv 可导入（swift 进程内走真基类+真注册表）
try:
    from swift.rewards.orm import AsyncORM, orms   # noqa: E402
except ImportError:  # pragma: no cover - 测试 venv 路径
    class AsyncORM:  # type: ignore[no-redef]
        def __init__(self, args=None, **kwargs):
            self.args = args

    orms = {}  # type: ignore[assignment]

from cae_gym.env import AbaqusBackend, CaeEnv   # noqa: E402
from cae_gym.llm import extract_deck            # noqa: E402
from cae_reward import ProblemSpec              # noqa: E402

PROBS_B1 = REPO / "cases" / "problems"
PROBS_B2 = REPO / "cases" / "problems-b2"

# 阶梯（预注册常量，勿在运行期改）
R_NO_DECK_OR_R0 = 0.0
R_DC_FAIL = 0.2
R_SOLVE_FAIL = 0.5
R_PASS = 1.0
EVIDENCE_KEEP_RATIO = 0.1   # 非边界样本随机留档比例（§2.3）


class CaeDeckReward(AsyncORM):

    def __init__(self, args=None, **kwargs):
        super().__init__(args, **kwargs)
        self.workers = int(os.environ.get("CAE_ORM_WORKERS", "6"))
        self.evidence_root = Path(os.environ.get(
            "CAE_ORM_EVIDENCE_DIR", REPO / "data" / "m5-grpo" / "evidence"))
        self.metrics_path = Path(os.environ.get(
            "CAE_ORM_METRICS", REPO / "data" / "m5-grpo" / "orm-metrics.jsonl"))
        self._specs: dict[str, ProblemSpec] = {}
        self._backend = self._make_backend()

    # 测试注入点：子类可换 FakeBackend（零 license 走同链）
    def _make_backend(self):
        return AbaqusBackend()

    def _keep_sample(self, step: int, pid: str, k: int, boundary: bool) -> bool:
        """留档决策（P2a）：boundary 必留；其余按 (step,pid,k) 派生种子的
        伪随机 10%——执行序无关、重跑重建同决策（keep_idx 可复现审计）。"""
        if boundary:
            return True
        return random.Random(f"{step}|{pid}|{k}").random() < EVIDENCE_KEEP_RATIO

    def _append_line(self, rec: dict) -> None:
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _spec(self, pid: str) -> ProblemSpec:
        if pid not in self._specs:
            for probs in (PROBS_B1, PROBS_B2):
                f = probs / pid / "spec.json"
                if f.exists():
                    self._specs[pid] = ProblemSpec.from_dict(
                        json.loads(f.read_text()))
                    break
            else:
                raise KeyError(f"pid {pid!r} 无 spec（problems/ 与 problems-b2/ 均无）")
        return self._specs[pid]

    def _score_one(self, completion: str, pid: str,
                   evidence_dir: Path | None) -> tuple[float, str]:
        """终轮 deck 计分（单轮 episode；过程不加分）。返回 (reward, stage)。"""
        deck = extract_deck(completion)
        if deck is None:
            return R_NO_DECK_OR_R0, "no_deck"
        env = CaeEnv(self._spec(pid), backend=self._backend,
                     evidence_dir=evidence_dir)
        res = env.step(deck)
        stage = res.info["stage"]
        if stage == "r0":
            return R_NO_DECK_OR_R0, "r0"
        if stage == "datacheck":
            return R_DC_FAIL, "datacheck"
        if res.done:
            return R_PASS, "solve"
        return R_SOLVE_FAIL, "solve_fail"

    async def __call__(self, completions, pid=None, **kwargs) -> list[float]:
        if os.environ.get("CAE_REWARD_REAL_SOLVER") != "1":
            raise RuntimeError(
                "CaeDeckReward 需 CAE_REWARD_REAL_SOLVER=1（烧 license token；"
                "测试注入 FakeBackend 时同样要设——守卫语义=显式启用）")
        if pid is None or not isinstance(pid, list) or len(pid) != len(completions):
            raise ValueError(
                f"pid 列缺失或与 completions 不等长（{pid!r} vs {len(completions)}）"
                "——数据集件须含 pid 列（M5 §3 契约）")
        state = kwargs.get("trainer_state")
        step = int(getattr(state, "global_step", -1)) if state is not None else -1
        step_dir = self.evidence_root / f"s{step:05d}"

        sem = asyncio.Semaphore(self.workers)

        async def one(text: str, p: str, k: int):
            ev_dir = step_dir / f"{p}-{k:03d}"
            async with sem:
                t0 = time.monotonic()
                try:
                    reward, stage = await asyncio.to_thread(
                        self._score_one, text, p, ev_dir)
                except Exception as exc:   # P2b：留断点现场再 re-raise
                    import traceback
                    self._append_line({
                        "step": step, "error": {
                            "pid": p, "k": k, "exc": repr(exc)[:300],
                            "tb_tail": traceback.format_exc()[-500:]}})
                    raise RuntimeError(
                        f"reward 评分失败（step={step} pid={p} k={k}，"
                        f"现场已记 orm-metrics）") from exc
                # 证据策略（§2.3）：R0 过且未全过=边界样本必留；其余按
                # (step,pid,k) 派生种子 10%（P2a 可复现）
                boundary = stage in ("datacheck", "solve_fail")
                keep = self._keep_sample(step, p, k, boundary)
                if not keep:
                    shutil.rmtree(ev_dir, ignore_errors=True)
                return k, reward, stage, keep, round(time.monotonic() - t0, 1)

        results = await asyncio.gather(*[
            one(c, p, k) for k, (c, p) in enumerate(zip(completions, pid))])
        rewards = [r[1] for r in sorted(results)]
        self._log_metrics(step, completions, results)
        return rewards

    def _log_metrics(self, step, completions, results) -> None:
        """全量留指标不留工件（§2.3）：每批一行 jsonl，供 §5 监控与判读。"""
        n = len(results)
        rs = sorted(r[1] for r in results)

        def q(frac: float) -> float:
            return rs[min(int(n * frac), n - 1)]

        stage_hist: dict[str, int] = {}
        for _, _, stage, _, _ in results:
            stage_hist[stage] = stage_hist.get(stage, 0) + 1
        no_deck = sum(1 for c in completions if extract_deck(c) is None)
        rec = {
            "step": step, "n": n,
            "stage_hist": stage_hist,
            "no_deck_rate": round(no_deck / n, 4),
            "reward": {
                "mean": round(sum(rs) / n, 4),
                "p10": q(0.1), "p50": q(0.5), "p90": q(0.9),
            },
            "completion_chars_mean": round(
                sum(len(c) for c in completions) / n, 1),
            "wall_s_max": max(r[4] for r in results),
            "keep_idx": [r[0] for r in results if r[3]],
        }
        self._append_line(rec)
        print(f"[cae_orm] step={step} {json.dumps(rec, ensure_ascii=False)}",
              flush=True)


orms["CaeDeckReward"] = CaeDeckReward

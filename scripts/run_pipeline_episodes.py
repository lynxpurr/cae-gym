"""M4 波 2 B 臂：glm-5.3 + gym 多轮纠错 episode × batch1 24 题（LIRAM-LIN 形态）。

与 A 臂（zero-shot）同模型/同温度/同首轮题面——唯一变量 = 纠错回路
（失败反馈逐轮喂回），测脚手架增量。评分同一台秤（R0-physical→dc→solve→R2）。

每轮烧 license（dc/solve 各一次 checkout）；须显式 CAE_REWARD_REAL_SOLVER=1。
环境：ZHIPU_API_KEY；ABAQUS_CMD 必填（本仓不提供默认安装路径）。
产物：m4-pipeline/{decks,rounds}/ + cases/problems/results/m4-pipeline-episodes-glm53.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cae_gym import CaeEnv, RewardConfig, run_episode  # noqa: E402
from cae_gym.llm import GlmPolicy  # noqa: E402

PROBS = REPO / "cases" / "problems"
WORK = REPO / "m4-pipeline"
RESULTS = PROBS / "results"
A_ARM = RESULTS / "m4-frontier-zeroshot-glm53.json"

MODEL = "glm-5.3"
TEMPERATURE = 0.6
MAX_TOKENS = 16384


class CountingBackend:
    """求解后端包装：计数 license checkout 次数（dc/solve 分列）。"""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.dc_calls = 0
        self.solve_calls = 0
        self._lock = threading.Lock()

    def datacheck(self, deck_path, workdir):
        with self._lock:
            self.dc_calls += 1
        return self.inner.datacheck(deck_path, workdir)

    def solve(self, deck_path, workdir):
        with self._lock:
            self.solve_calls += 1
        return self.inner.solve(deck_path, workdir)


class RecordingPolicy:
    """包装真策略：逐轮记录 obs（含上一轮完整反馈）与产出的 deck 全文。"""

    def __init__(self, inner: GlmPolicy) -> None:
        self.inner = inner
        self.observations: list[str] = []
        self.decks: list[str] = []

    def __call__(self, obs: str) -> str:
        self.observations.append(obs)
        try:
            deck = self.inner(obs)
        except Exception:
            self.decks.append("")   # 保持三列表等长（generation error 占位）
            raise
        self.decks.append(deck)
        return deck


def run_one(pid: str, *, max_rounds: int = 15,
            make_policy=None, make_backend=None, work: Path | None = None) -> dict:
    """单题 episode。make_policy/make_backend 可注入（测试用 Fake，真跑默认 Glm/Abaqus）。"""
    work = work or WORK
    from cae_reward import ProblemSpec
    spec = ProblemSpec.from_dict(
        json.loads((PROBS / pid / "spec.json").read_text()))
    policy = RecordingPolicy(make_policy() if make_policy else GlmPolicy(
        model=MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS))
    backend = CountingBackend(make_backend() if make_backend else _real_backend())

    traj = run_episode(policy, spec,
                       env=CaeEnv(spec, backend=backend,
                                  cfg=RewardConfig(round_decay=0.9),
                                  evidence_dir=work / "evidence" / pid),
                       max_rounds=max_rounds)

    # 逐轮产物落盘：deck 全文（文本入 git）+ 元数据（head 截断，raw 不落盘）
    deck_dir = work / "decks" / pid
    round_recs = []
    for i, (r, obs, deck) in enumerate(
            zip(traj.rounds, policy.observations, policy.decks), start=1):
        if deck:
            deck_dir.mkdir(parents=True, exist_ok=True)
            (deck_dir / f"r{i:02d}.inp").write_text(deck, encoding="utf-8")
        round_recs.append({
            "round": r.round_idx, "stage": r.stage,
            "score": r.score.total, "layers": r.score.layers,
            "deck_head": r.deck_head, "feedback_head": r.feedback_head,
            "obs_head": obs[:300],
        })
    usage = policy.inner.usage_total
    return {
        "id": pid, "solved_round": traj.solved_round,
        "rounds_n": len(traj.rounds), "rounds": round_recs,
        "reward": round(traj.reward, 4), "wall_s": traj.total_wall_s,
        "api_calls": policy.inner.calls, "usage": usage,
        "license": {"dc": backend.dc_calls, "solve": backend.solve_calls},
    }


def _real_backend():
    from cae_gym.env import AbaqusBackend
    return AbaqusBackend()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（调试）")
    ap.add_argument("--max-rounds", type=int, default=15)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if os.environ.get("CAE_REWARD_REAL_SOLVER") != "1":
        sys.exit("拒绝运行：需 CAE_REWARD_REAL_SOLVER=1（每轮烧 license token）")

    manifest = json.loads((PROBS / "MANIFEST.json").read_text())
    items = manifest["problems"]
    if args.limit:
        items = items[:args.limit]
    print(f"[B臂] glm-5.3 + gym 纠错 episode x{len(items)} "
          f"(max_rounds={args.max_rounds}, workers={args.workers})...", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(
            lambda p: run_one(p["id"], max_rounds=args.max_rounds), items))
    by_id = {p["id"]: p for p in items}
    for r in results:
        r["family"], r["split"] = by_id[r["id"]]["family"], by_id[r["id"]]["split"]
        print(f"  {r['id']} solved_r={r['solved_round']} rounds={r['rounds_n']} "
              f"reward={r['reward']} wall={r['wall_s']}s "
              f"stages={[x['stage'] for x in r['rounds']]}", flush=True)

    solved = [r for r in results if r["solved_round"] is not None]
    first_round = [r for r in solved if r["solved_round"] == 1]
    hist: dict[str, int] = {}
    for r in solved:
        hist[str(r["solved_round"])] = hist.get(str(r["solved_round"]), 0) + 1

    summary = {
        "model": MODEL, "temperature": TEMPERATURE,
        "max_rounds": args.max_rounds, "round_decay": 0.9,
        "total": len(results),
        "solved": len(solved),
        "first_round_solved": len(first_round),
        "solved_round_histogram": dict(sorted(hist.items(),
                                              key=lambda kv: int(kv[0]))),
        "avg_reward": round(sum(r["reward"] for r in results) / len(results), 4),
        "usage_total": {
            k: sum(r["usage"].get(k, 0) for r in results)
            for k in ("prompt_tokens", "completion_tokens")},
        "license_calls": {
            "dc": sum(r["license"]["dc"] for r in results),
            "solve": sum(r["license"]["solve"] for r in results)},
        "results": results,
    }

    # A/B 臂逐题对照（A 臂结果在场则附）
    if A_ARM.exists():
        a_by_id = {r["id"]: r for r in json.loads(A_ARM.read_text())["results"]}
        summary["vs_arm_a"] = {
            r["id"]: {"a_ok": a_by_id.get(r["id"], {}).get("ok"),
                      "b_solved_round": r["solved_round"]}
            for r in results}

    out = RESULTS / "m4-pipeline-episodes-glm53.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

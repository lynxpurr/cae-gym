"""多轮纠错 episode（B 臂评测形态 = LIRAM-LIN 15 轮；M5 RL 的 rollout 同构）。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from cae_reward import ProblemSpec
from .env import CaeEnv
from .reward import RewardConfig, RoundScore, episode_reward


@dataclass
class RoundRecord:
    round_idx: int
    deck_head: str                    # 前 3 行（轨迹审计用）
    score: RoundScore
    feedback_head: str
    stage: str


@dataclass
class Trajectory:
    spec_id: str
    rounds: list[RoundRecord] = field(default_factory=list)
    solved_round: int | None = None
    reward: float = 0.0
    total_wall_s: float = 0.0


def run_episode(policy: Callable[[str], str], spec: ProblemSpec, *,
                env: CaeEnv | None = None, max_rounds: int = 15,
                cfg: RewardConfig = RewardConfig()) -> Trajectory:
    """policy(obs)->deck_text；生成异常消耗一轮并以格式反馈继续（不中断 episode）。"""
    env = env or CaeEnv(spec, cfg=cfg)
    traj = Trajectory(spec_id=spec.id)
    t0 = time.monotonic()
    obs = env.reset()
    for k in range(1, max_rounds + 1):
        try:
            deck = policy(obs)
        except Exception as e:  # noqa: BLE001
            deck = ""
            err = f"generation error: {e!r}"
        res = env.step(deck) if deck else None
        if deck:
            traj.rounds.append(RoundRecord(
                round_idx=k, deck_head="\n".join(deck.splitlines()[:3]),
                score=res.score, feedback_head=res.feedback.splitlines()[1][:100]
                if len(res.feedback.splitlines()) > 1 else "",
                stage=res.info.get("stage", "?")))
            if res.done:
                traj.solved_round = k
                break
            obs = res.feedback
        else:
            from .reward import RoundScore as _RS
            traj.rounds.append(RoundRecord(
                round_idx=k, deck_head="", score=_RS(total=0.0),
                feedback_head=err[:100], stage="generation"))
            obs = ("Your reply contained no extractable .inp. Output ONLY the "
                   "complete .inp file inside a single ``` fenced code block.")
    traj.reward = episode_reward([r.score for r in traj.rounds], traj.solved_round, cfg)
    traj.total_wall_s = round(time.monotonic() - t0, 2)
    return traj

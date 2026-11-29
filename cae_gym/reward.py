"""分层奖励（R0–R2，M4.5/M5 用的 RLVR 奖励函数）。

设计立场：
- 纯函数、确定性（同轨迹同分）——GRPO 组内可比的前提；
- R0 硬门：物理规格不符即终止本轮（不给求解机会）——挡住最危险的 hacking
  （零载荷平凡收敛/偷改边界：收敛本身不能得分）；
- 部分信用给梯度：R0 六类核对按通过比例计分；收敛但超容差给小额收敛卫生分；
- 轮次衰减由 episode 层施加（奖励随"几轮收敛"递减），本模块只算单轮质量分。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cae_reward.r0 import Violation
from cae_reward.r0_physical import R0PhysicalResult
from cae_reward.r2 import R2Result

R0_CATEGORIES = ("loads", "boundary", "material", "mesh", "step", "probe")


@dataclass(frozen=True)
class RewardConfig:
    w_r0: float = 0.2
    w_r1: float = 0.3
    w_r2: float = 0.5
    converged_out_of_tol: float = 0.3   # 收敛卫生分（超容差时 R2 的部分信用）
    round_decay: float = 0.9            # 每多一轮，episode 终奖 ×0.9


@dataclass
class RoundScore:
    total: float
    layers: dict[str, float] = field(default_factory=dict)
    terminal: bool = False       # 本轮是否已终结（R2 过或 episode 截断）
    r0_categories: dict[str, bool] = field(default_factory=dict)


def _r0_category_passed(code: str) -> str:
    if code.startswith("loads") or code.startswith("deck_parse"):
        return "loads"
    if code.startswith("boundary"):
        return "boundary"
    if code.startswith("material"):
        return "material"
    if code.startswith("element") or code == "probe_node_missing":
        return "mesh"
    if code.startswith(("step", "procedure")):
        return "step"
    if code.startswith("probe"):
        return "probe"
    return "loads"  # 未知违规保守计入载荷类


def score_round(r0: R0PhysicalResult, dc_passed: bool | None,
                r2: R2Result | None, cfg: RewardConfig = RewardConfig()) -> RoundScore:
    cats = {c: True for c in R0_CATEGORIES}
    for v in r0.violations:
        cats[_r0_category_passed(v.code)] = False
    r0_frac = sum(cats.values()) / len(R0_CATEGORIES)
    score = RoundScore(total=0.0, r0_categories=cats)

    if not r0.passed:
        # R0 硬门：本轮终结于文本核对，不给求解机会
        score.total = cfg.w_r0 * r0_frac
        score.layers = {"r0": r0_frac, "r1": 0.0, "r2": 0.0}
        score.terminal = True
        return score

    score.layers = {"r0": 1.0, "r1": 0.0, "r2": 0.0}
    if not dc_passed:                       # datacheck 失败（含 None=未跑）
        score.total = cfg.w_r0
        return score
    score.layers["r1"] = 1.0

    if r2 is None or not r2.passed:
        converged = bool(r2 and r2.sta_completed and r2.values)
        r2_part = cfg.converged_out_of_tol if converged else 0.0
        score.layers["r2"] = r2_part
        score.total = cfg.w_r0 + cfg.w_r1 + cfg.w_r2 * r2_part
        score.terminal = bool(r2 and r2.sta_completed and not r2.failures) is False
        return score

    score.layers["r2"] = 1.0
    score.total = cfg.w_r0 + cfg.w_r1 + cfg.w_r2
    score.terminal = True
    return score


def episode_reward(round_scores: list[RoundScore], solved_round: int | None,
                   cfg: RewardConfig = RewardConfig()) -> float:
    """solved_round 为 1 起索引的收敛轮；None=未解出（episode 奖励=各轮分中最大值×0.5）。"""
    if solved_round is not None and 1 <= solved_round <= len(round_scores):
        return round_scores[solved_round - 1].total * (cfg.round_decay ** (solved_round - 1))
    if round_scores:
        return max(s.total for s in round_scores) * 0.5
    return 0.0

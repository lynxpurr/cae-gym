"""gym 真求解集成（烧 license；默认 skip，CAE_REWARD_REAL_SOLVER=1 且设 ABAQUS_CMD 开启）。

Echo 策略剧本：第 1 轮 CIRC 截面坑 deck（M4 波 1 t01 实拍错误形态），
第 2 轮正确 deck——真 datacheck/solve 走完整真值链。
"""

import json
from pathlib import Path

import pytest

from cae_gym import CaeEnv, run_episode
from cae_gym.env import AbaqusBackend
from cae_reward import ProblemSpec

REPO = Path(__file__).resolve().parents[1]
PROBS = REPO / "cases" / "problems"


@pytest.mark.real_solver
def test_two_round_episode_with_real_solver(tmp_path, real_solver_cmd):
    spec = ProblemSpec.from_dict(
        json.loads((PROBS / "b1-t01" / "spec.json").read_text()))
    good = (PROBS / "b1-t01" / "deck.inp").read_text()
    # 第 1 轮：数据行序颠倒的 CIRC 截面（波 1 t01 同型错误）
    bad = good.replace("*BEAM SECTION, ELSET=BEAM, MATERIAL=MAT, SECTION=CIRC\n5\n0., 0., 1.",
                       "*BEAM SECTION, ELSET=BEAM, MATERIAL=MAT, SECTION=CIRC\n0., 1., 0.\n5.")
    assert bad != good, "剧本变体未生效"
    decks = iter([bad, good])
    env = CaeEnv(spec, backend=AbaqusBackend(abaqus=real_solver_cmd))
    traj = run_episode(lambda obs: next(decks), spec, env=env, max_rounds=3)
    assert traj.solved_round == 2
    assert traj.rounds[0].stage == "datacheck"
    assert "BEAMSECTION" in traj.rounds[0].feedback_head or \
           traj.rounds[0].score.layers["r1"] == 0.0
    print(f"\n[gym-real] rounds={len(traj.rounds)} reward={traj.reward:.3f} "
          f"wall={traj.total_wall_s}s")

"""真求解端到端（烧 license token，默认 skip；CAE_REWARD_REAL_SOLVER=1 且设 ABAQUS_CMD 开启）。

证据跑：datacheck → solve → R2 真值链裁决，全程走 cae_reward 库代码路径。
产物留在临时目录，不入仓。
"""

import subprocess
from pathlib import Path

import pytest

from cae_reward import load_spec, run_datacheck, r2_verdict

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "cases" / "m1-smoke"


@pytest.mark.real_solver
def test_full_episode_m1_s1(tmp_path, real_solver_cmd):
    deck = (CASES / "m1-s1-cantilever-b31.inp").resolve()
    dc = run_datacheck(deck, tmp_path, abaqus=real_solver_cmd, job="m2ev")
    assert dc.passed, dc.errors

    solve = subprocess.run(
        [real_solver_cmd, "job=m2ev", f"input={deck}", "interactive"],
        cwd=tmp_path, capture_output=True, text=True, timeout=300,
        stdin=subprocess.DEVNULL)
    out = solve.stdout + solve.stderr   # 退出码仅观察，不裁决

    sta = (tmp_path / "m2ev.sta").read_text(errors="replace")
    dat = (tmp_path / "m2ev.dat").read_text(errors="replace")
    spec = load_spec(CASES / "specs" / "m1-s1-cantilever-b31.json")
    res = r2_verdict(tmp_path / "m2ev.odb", sta, dat, spec.outputs)
    assert res.passed, res.failures
    print(f"\n[real_solver] rc(solve)={solve.returncode} "
          f"u2={res.values['U2@N11']['value']:.7f} "
          f"rel={res.values['U2@N11']['rel_err_pct']:.3f}% "
          f"dc_wall={dc.wall_s:.2f}s")

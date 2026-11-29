"""R1 datacheck 门：语法/数据合法性裁决。

真值链纪律：不读退出码（Abaqus 拒绝命令行、分析中止都可能退 0）。
裁决依据 = stdout 的 "Abaqus Error" 句子 + "Abaqus JOB <job> COMPLETED" 标记
+ .dat 内 ***ERROR 行。单元测试只用固定日志夹具；真求解经
CAE_REWARD_REAL_SOLVER=1 门控（conftest 同时做许可卫生：PATH 剔除 abaqus）。
"""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

_ABAQUS_ERROR = re.compile(r"abaqus\s+error", re.IGNORECASE)
_DAT_ERROR = re.compile(r"^\s*\*\*\*\s*ERROR", re.IGNORECASE | re.MULTILINE)
_JOB_COMPLETED = re.compile(r"Abaqus\s+JOB\s+\S+\s+COMPLETED", re.IGNORECASE)


@dataclass
class R1Verdict:
    passed: bool
    errors: list[str] = field(default_factory=list)
    completed: bool = False
    source: str = "stdout"


def verdict_from_stdout(text: str, dat_text: str | None = None) -> R1Verdict:
    errors = [ln.strip() for ln in text.splitlines() if _ABAQUS_ERROR.search(ln)]
    completed = bool(_JOB_COMPLETED.search(text))
    if dat_text:
        errors += [ln.strip() for ln in dat_text.splitlines() if _DAT_ERROR.search(ln)]
    return R1Verdict(passed=(not errors and completed), errors=errors,
                     completed=completed)


@dataclass
class R1RunResult(R1Verdict):
    wall_s: float = 0.0
    returncode: int | None = None   # 仅记录供观察，绝不参与裁决
    stdout: str = ""
    workdir: str = ""


def run_datacheck(deck_path: str | Path, workdir: str | Path, *,
                  abaqus: str = "abaqus", job: str | None = None,
                  timeout_s: float = 180.0) -> R1RunResult:
    deck = Path(deck_path).resolve()
    job = job or deck.stem
    cmd = [abaqus, f"job={job}", f"input={deck}", "datacheck", "interactive"]
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd, cwd=str(workdir), capture_output=True, text=True,
        errors="replace", timeout=timeout_s, stdin=subprocess.DEVNULL)
    wall = time.monotonic() - t0
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    dat = Path(workdir) / f"{job}.dat"
    dat_text = dat.read_text(errors="replace") if dat.exists() else None
    v = verdict_from_stdout(out, dat_text)
    return R1RunResult(passed=v.passed, errors=v.errors, completed=v.completed,
                       wall_s=wall, returncode=proc.returncode, stdout=out,
                       workdir=str(workdir))

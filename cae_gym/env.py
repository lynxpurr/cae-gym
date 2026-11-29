"""CaeEnv：单题 episode 环境（gym 形态，B 臂评测与 M5 RL 共用）。

step(deck_text) 的裁决链 = R0-physical →（硬门通过才求解）datacheck → solve → R2。
求解后端可注入：AbaqusBackend（真求解，烧 license，需设 ABAQUS_CMD）/ FakeBackend（测试夹具，零 license）。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Protocol

from cae_reward import ProblemSpec, parse_inp, r2_verdict, run_datacheck
from cae_reward.r0_physical import R0PhysicalResult, check_spec_physical, probe_node
from .reward import RewardConfig, RoundScore, score_round


class SolverBackend(Protocol):
    # 是否产出真实 .odb；解析律后端置 False，R2 据此放宽 odb 存在性检查
    produces_odb: bool

    def datacheck(self, deck_path: Path, workdir: Path): ...
    def solve(self, deck_path: Path, workdir: Path): ...


def abaqus_cmd() -> str:
    """真求解器命令：只认 ABAQUS_CMD，本仓不提供默认安装路径。"""
    cmd = os.environ.get("ABAQUS_CMD")
    if not cmd:
        raise RuntimeError(
            "未配置 Abaqus 命令：请设 ABAQUS_CMD 指向本机 abaqus 可执行文件")
    return cmd


class AbaqusBackend:
    """真求解后端（每次 datacheck/solve 各烧一次 license checkout）。"""

    def __init__(self, abaqus: str | None = None) -> None:
        self.abaqus = abaqus or abaqus_cmd()

    def datacheck(self, deck_path: Path, workdir: Path):
        return run_datacheck(deck_path, workdir, abaqus=self.abaqus, job="gym")

    def solve(self, deck_path: Path, workdir: Path):
        subprocess.run(
            [self.abaqus, "job=gym", f"input={Path(deck_path).resolve()}",
             "interactive"],
            cwd=str(workdir), capture_output=True, timeout=300,
            stdin=subprocess.DEVNULL)
        sta = workdir / "gym.sta"
        dat = workdir / "gym.dat"
        return (sta.read_text(errors="replace") if sta.exists() else "",
                dat.read_text(errors="replace") if dat.exists() else "",
                workdir / "gym.odb")


class FakeBackend:
    """测试后端：按 deck 内容标记回放预置结果，零 license。"""

    def __init__(self, *, dc_ok_cases: set[str] | None = None,
                 solve_ok_cases: set[str] | None = None) -> None:
        self.dc_ok_cases = dc_ok_cases or set()      # deck 全文 sha 片段判定
        self.solve_ok_cases = solve_ok_cases or set()

    def datacheck(self, deck_path: Path, workdir: Path):
        from cae_reward import verdict_from_stdout
        text = Path(deck_path).read_text()
        ok = any(marker in text for marker in self.dc_ok_cases) if self.dc_ok_cases else True
        log = "Abaqus JOB gym COMPLETED" if ok else \
            "Abaqus Error: ***ERROR: in keyword *ELEMENT, file gym.inp"
        return verdict_from_stdout(log)

    def solve(self, deck_path: Path, workdir: Path):
        text = Path(deck_path).read_text()
        ok = any(marker in text for marker in self.solve_ok_cases) if self.solve_ok_cases else True
        if ok:
            # 迷你 .dat 节点表（列头齐全才能被 r2 解析器映射字段）；.odb 实体占位
            dat = ("N O D E   O U T P U T\n"
                   "   THE FOLLOWING TABLE IS PRINTED FOR NODES BELONGING TO NODE SET TIP\n"
                   "       NODE FOOT-  U1             U2\n"
                   "            NOTE\n"
                   "        11      3.9614256E-19 -1.9180000E-01\n")
            odb = workdir / "gym.odb"
            odb.write_bytes(b"fake-odb")
            return ("THE ANALYSIS HAS COMPLETED SUCCESSFULLY\n", dat, odb)
        return ("THE ANALYSIS HAS NOT BEEN COMPLETED\n", "", None)


@dataclass
class StepResult:
    score: RoundScore
    feedback: str
    done: bool                     # R2 全过 = True（episode 成功）
    info: dict[str, Any] = field(default_factory=dict)


class CaeEnv:
    def __init__(self, spec: ProblemSpec, *, backend: SolverBackend | None = None,
                 prompter: Callable[[ProblemSpec], str] | None = None,
                 cfg: RewardConfig = RewardConfig(),
                 evidence_dir: Path | None = None) -> None:
        self.spec = spec
        self.backend = backend or AbaqusBackend()
        self.prompter = prompter
        self.cfg = cfg
        self.round = 0
        # 证据钩子（M5 §2.3）：非 None 时逐轮留档 solve 工件到
        # evidence_dir/rNN/（.sta/.dat/.odb，.com 略）；dc 败轮工件同样留
        # （小、无 .odb）；R0 败在 tempdir 之前无工件。RL 侧留档策略
        # （边界样本+随机 10%）由调用方决定是否注入本目录——环境只管落盘
        self.evidence_dir = evidence_dir

    def _keep_evidence(self, wdp: Path) -> None:
        if self.evidence_dir is None:
            return
        srcs = [wdp / n for n in ("gym.sta", "gym.dat", "gym.odb")
                if (wdp / n).exists()]
        if not srcs:
            return
        dest = self.evidence_dir / f"r{self.round:02d}"
        dest.mkdir(parents=True, exist_ok=True)
        for s in srcs:
            shutil.copy2(s, dest / s.name)

    def reset(self) -> str:
        self.round = 0
        if self.prompter is not None:
            return self.prompter(self.spec)
        from .prompts import render_prompt_for_spec
        return render_prompt_for_spec(self.spec)

    def step(self, deck_text: str) -> StepResult:
        self.round += 1
        # 解析宽拦（judge_one 同惯例，M5 首跑实录补）：解析器抛异常的
        # 坏 deck 记 stage=r0 违规，不炸 episode/训练批
        try:
            ir = parse_inp(text=deck_text)
        except Exception as exc:  # noqa: BLE001
            from cae_reward.r0 import Violation
            from .prompts import render_feedback
            r0 = R0PhysicalResult(
                passed=False,
                violations=[Violation("deck_parse_error", repr(exc)[:200])])
            return StepResult(score=score_round(r0, None, None, self.cfg),
                              feedback=render_feedback(r0=r0),
                              done=False,
                              info={"stage": "r0", "probe_node": None,
                                    "advisory": []})
        r0 = check_spec_physical(deck_text, ir, self.spec)

        if not r0.passed:
            from .prompts import render_feedback
            return StepResult(
                score=score_round(r0, None, None, self.cfg),
                feedback=render_feedback(r0=r0),
                done=False,
                info={"stage": "r0", "probe_node": r0.probe_node,
                      "advisory": r0.advisory})

        with tempfile.TemporaryDirectory(prefix="gym-") as wd:
            wdp = Path(wd)
            deck = wdp / "deck.inp"
            deck.write_text(deck_text, encoding="utf-8")
            try:
                dc = self.backend.datacheck(deck, wdp)
                if not dc.passed:
                    from .prompts import render_feedback
                    return StepResult(
                        score=score_round(r0, False, None, self.cfg),
                        feedback=render_feedback(r0=r0, dc=dc),
                        done=False,
                        info={"stage": "datacheck", "dc_errors": dc.errors[:5]})

                sta, dat, odb = self.backend.solve(deck, wdp)
                pn, _src = probe_node(deck_text, ir)
                out0 = self.spec.outputs[0]
                probe_out = replace(out0, node=pn) if pn is not None else out0
                r2 = r2_verdict(odb, sta, dat, [probe_out],
                                require_odb=getattr(self.backend, "produces_odb", True))
                from .prompts import render_feedback
                return StepResult(
                    score=score_round(r0, True, r2, self.cfg),
                    feedback=render_feedback(r0=r0, r2=r2),
                    done=r2.passed,
                    info={"stage": "solve", "probe_node": pn,
                          "rel_err_pct": next(iter(r2.values.values()), {}).get("rel_err_pct")})
            finally:
                self._keep_evidence(wdp)

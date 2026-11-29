"""用当前的 R0 评分器重判仓里已公开的 deck，与评测记录逐题对比（只读，零 license）。

R0（规格核对）是纯函数，不需要 Abaqus；datacheck / solve / R2 三层要真求解，不在本脚本范围内。
评测记录里每题的 r0_passed 与 r0_violations 来自当时的评分器版本。对不上的条目逐条列出：
评分器修正之后由判负变为通过的 deck 就体现在这里，经过见 docs/training-log.md。

对比的是"通过与否"和"违规代码集合"两层；违规详情里的数值不比。
解析异常按 scripts/judge_decks.py 的同一条路记作 parse_error，不炸批。

用法：python scripts/recheck_r0.py        （在仓根目录执行）
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))          # 没有安装包时，也可以从仓根直接运行

from cae_reward import ProblemSpec, parse_inp  # noqa: E402
from cae_reward.r0_physical import check_spec_physical  # noqa: E402

_CODE = re.compile(r"^\[(\w+)\]")


def codes(strings) -> list[str]:
    """记录里的违规是 "[代码] 详情" 字符串；解析异常记作 "parse_error: …"。"""
    out = []
    for s in strings or []:
        m = _CODE.match(str(s))
        out.append(m.group(1) if m else ("parse_error" if str(s).startswith("parse_error") else str(s)[:40]))
    return sorted(out)


def now_r0(probs: str, pid: str, deck: Path) -> tuple[bool, list[str]]:
    spec = ProblemSpec.from_dict(json.loads((REPO / probs / pid / "spec.json").read_text()))
    text = deck.read_text(errors="replace")
    try:
        ir = parse_inp(text=text)
    except Exception:                                   # noqa: BLE001
        return False, ["parse_error"]
    res = check_spec_physical(text, ir, spec)
    return bool(res.passed), sorted(v.code for v in res.violations)


def eval_files() -> list[str]:
    """data/m45 下的评测文件：优先用 git ls-files（只看已跟踪的）；不是 git 检出时退回文件系统。"""
    try:
        out = subprocess.run(["git", "ls-files", "data/m45"], cwd=REPO, check=True,
                             capture_output=True, text=True).stdout.split()
        return sorted(ev for ev in out if ev.endswith("eval-host-a.json"))
    except subprocess.CalledProcessError:
        return sorted(p.relative_to(REPO).as_posix() for p in (REPO / "data/m45").glob("*/eval-host-a.json"))


def main() -> int:
    jobs: list[tuple[str, str, Path, str]] = []          # (评测 JSON, 题集目录, deck 目录, 标签)
    for ev in eval_files():
        if not ev.endswith("eval-host-a.json"):
            continue
        run = Path(ev).parent.name
        probs = "cases/problems-b2" if run.startswith("genobs") else "cases/problems"
        jobs.append((ev, probs, REPO / "data/m45" / run / "decks", run))
    jobs.append(("cases/problems/results/m4-frontier-zeroshot-glm53.json",
                 "cases/problems", REPO / "m4-frontier/decks", "frontier-batch1"))
    jobs.append(("cases/problems-b2/results/m4-b2-frontier-zeroshot-glm53.json",
                 "cases/problems-b2", REPO / "m4-b2-frontier/decks", "frontier-batch2-r1"))
    for v in ("v2", "v3", "v4", "v5", "v6"):
        jobs.append((f"cases/problems-b2/results/m4-b2-frontier-zeroshot-glm53-{v}.json",
                     "cases/problems-b2", REPO / f"m4-b2-frontier-{v}/decks", f"frontier-batch2-{v}"))

    total = same_verdict = same_full = 0
    flips: list[str] = []
    code_diffs: list[str] = []
    for ev, probs, decks, label in jobs:
        rs = json.loads((REPO / ev).read_text())["results"]
        n = sv = sf = 0
        for r in rs:
            deck = decks / f"{r['id']}.inp"
            if not deck.exists():
                continue
            n += 1
            rec = (bool(r.get("r0_passed")), codes(r.get("r0_violations")))
            cur = now_r0(probs, r["id"], deck)
            if rec[0] != cur[0]:
                flips.append(f"{label} {r['id']}: 记录 passed={rec[0]} {rec[1]} | 当前 passed={cur[0]} {cur[1]}")
            else:
                sv += 1
                if rec[1] == cur[1]:
                    sf += 1
                else:
                    code_diffs.append(f"{label} {r['id']}: 记录 {rec[1]} | 当前 {cur[1]}")
        total += n
        same_verdict += sv
        same_full += sf
        print(f"{label:34s} 通过与否 {sv}/{n} 一致；违规代码集合 {sf}/{n} 一致")
    print(f"\n合计：通过与否 {same_verdict}/{total} 一致；连违规代码也一致 {same_full}/{total}")
    print(f"判定翻转 {len(flips)} 处：")
    for f in flips:
        print("  ", f)
    print(f"判定相同但违规代码集合不同 {len(code_diffs)} 处：")
    for f in code_diffs:
        print("  ", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

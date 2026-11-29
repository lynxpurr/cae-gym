"""教程语料 R1 datacheck 质控（烧 license：每副 deck 一次 checkout；须显式开启）。

用法：CAE_REWARD_REAL_SOLVER=1 .venv/bin/python scripts/qc_corpus_datacheck.py
只跑 R0 结构质控通过者（R0 硬败例已无 datacheck 意义）；判读走真值链
（R1 verdict：stdout "Abaqus Error"/JOB COMPLETED + .dat ***ERROR），不读退出码。
产物：m45-corpus/qc-r1.json（cid → verdict/首错/墙钟），工作目录 dc-work/ 不入 git。
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cae_reward import run_datacheck  # noqa: E402

from cae_gym.env import abaqus_cmd  # noqa: E402
OUT = REPO / "m45-corpus"
WORK = OUT / "dc-work"


def main() -> None:
    if os.environ.get("CAE_REWARD_REAL_SOLVER") != "1":
        sys.exit("拒绝运行：需 CAE_REWARD_REAL_SOLVER=1（会烧 license token）")
    qc0 = json.loads((OUT / "qc-r0.json").read_text())
    todo = [cid for cid, r in qc0["reports"].items() if r["passed"]]
    print(f"R0 通过 {len(todo)}/{qc0['total']}，逐副 datacheck（串行）", flush=True)

    WORK.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    t_all = time.monotonic()
    for i, cid in enumerate(sorted(todo), start=1):
        wd = WORK / cid
        wd.mkdir(exist_ok=True)
        # 复制 deck 进独立工作目录：job 名与产物隔离，避免同名 .dat 串扰
        deck = wd / f"{cid}.inp"
        deck.write_text((OUT / "decks" / f"{cid}.inp").read_text(), encoding="utf-8")
        r = run_datacheck(deck, wd, abaqus=abaqus_cmd(), job=cid)
        results[cid] = {"passed": r.passed, "completed": r.completed,
                        "errors": r.errors[:5], "wall_s": round(r.wall_s, 1)}
        mark = "PASS" if r.passed else "FAIL"
        print(f"[{i}/{len(todo)}] {mark} {cid} {r.wall_s:.0f}s "
              f"{r.errors[:1] if r.errors else ''}", flush=True)

    summary = {
        "total": len(results),
        "pass": sum(1 for r in results.values() if r["passed"]),
        "fail": sum(1 for r in results.values() if not r["passed"]),
        "wall_s_total": round(time.monotonic() - t_all, 1),
        "results": results,
    }
    (OUT / "qc-r1.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("total", "pass", "fail", "wall_s_total")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

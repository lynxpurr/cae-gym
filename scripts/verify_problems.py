"""batch1 全批真求解验证（烧 license：每题一次 checkout；须显式开启）。

用法：CAE_REWARD_REAL_SOLVER=1 .venv/bin/python scripts/verify_problems.py
判读走真值链（R1 verdict + R2 .sta/.dat），退出码不参与裁决。
产物：cases/problems/results/batch1-verification.json（题号/sta/逐输出 rel_err/pass/墙钟）
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cae_reward import ProblemSpec, r2_verdict, run_datacheck  # noqa: E402

from cae_gym.env import abaqus_cmd  # noqa: E402
PROBS = REPO / "cases" / "problems"


def verify_one(pid: str) -> dict:
    spec = ProblemSpec.from_dict(json.loads((PROBS / pid / "spec.json").read_text()))
    deck = (PROBS / pid / "deck.inp").resolve()
    with tempfile.TemporaryDirectory(prefix=f"m3v-{pid}-") as wd:
        t0 = time.monotonic()
        dc = run_datacheck(deck, wd, abaqus=abaqus_cmd(), job="v")
        if not dc.passed:
            return {"id": pid, "pass": False, "stage": "datacheck",
                    "errors": dc.errors[:3], "wall_s": round(time.monotonic() - t0, 2)}
        subprocess.run(
            [abaqus_cmd(), "job=v", f"input={deck}", "interactive"],
            cwd=wd, capture_output=True, text=True, timeout=300,
            stdin=subprocess.DEVNULL)
        wall = time.monotonic() - t0
        wd = Path(wd)
        sta = (wd / "v.sta").read_text(errors="replace") if (wd / "v.sta").exists() else ""
        dat = (wd / "v.dat").read_text(errors="replace") if (wd / "v.dat").exists() else ""
        res = r2_verdict(wd / "v.odb", sta, dat, spec.outputs)
        return {"id": pid, "pass": res.passed, "wall_s": round(wall, 2),
                "sta_completed": res.sta_completed,
                "values": res.values, "failures": res.failures[:3]}


def main() -> None:
    if os.environ.get("CAE_REWARD_REAL_SOLVER") != "1":
        sys.exit("拒绝运行：需 CAE_REWARD_REAL_SOLVER=1（会烧 license token）")
    manifest = json.loads((PROBS / "MANIFEST.json").read_text())
    results = []
    for p in manifest["problems"]:
        r = verify_one(p["id"])
        r["family"], r["split"] = p["family"], p["split"]
        results.append(r)
        mark = "PASS" if r["pass"] else "FAIL"
        extra = {k: round(v["rel_err_pct"], 3)
                 for k, v in r.get("values", {}).items()} or r.get("failures", [])
        print(f"[{mark}] {r['id']} {r.get('wall_s','?')}s {extra}", flush=True)

    summary = {
        "total": len(results),
        "pass": sum(1 for r in results if r["pass"]),
        "fail": sum(1 for r in results if not r["pass"]),
        "by_split": {s: {"pass": sum(1 for r in results if r["split"] == s and r["pass"]),
                         "total": sum(1 for r in results if r["split"] == s)}
                     for s in ("train", "heldout")},
        "results": results,
    }
    out = PROBS / "results" / "batch1-verification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"},
                     ensure_ascii=False))
    sys.exit(0 if summary["fail"] == 0 else 1)


if __name__ == "__main__":
    main()

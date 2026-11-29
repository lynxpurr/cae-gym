"""对已生成的 deck 批量复跑 R0–R2 判分（不推理，只求解；烧 license）。

评测入口：推理节点（产出 deck 后）与第二评测节点（收到 deck 后独立复跑，
交叉验证评分器与求解判定）共用同一入口，结果 schema 见 docs/m45-results-schema.md。

用法：CAE_REWARD_REAL_SOLVER=1 .venv/bin/python scripts/judge_decks.py \
        --decks <dir> --out <json> --machine host-a [--run <run-id>]
约定：decks/<pid>.inp 与 cases/problems/<pid>/spec.json 对齐；真值链判读，
不读退出码。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cae_reward import ProblemSpec, parse_inp, r2_verdict, run_datacheck  # noqa: E402
from cae_reward.r0_physical import check_spec_physical, probe_node  # noqa: E402

from cae_gym.env import abaqus_cmd  # noqa: E402
PROBS = REPO / "cases" / "problems"
EVIDENCE_FILES = ("m45.sta", "m45.dat", "m45.odb")   # .com 略（M5 §2.3）


def _keep_evidence(wdp: Path, evidence_dir: Path | None, pid: str) -> None:
    """证据钩子（M5 §2.3）：tempdir 清理前留档求解工件到 evidence/<pid>/。"""
    if evidence_dir is None:
        return
    srcs = [wdp / n for n in EVIDENCE_FILES if (wdp / n).exists()]
    if not srcs:
        return
    dest = evidence_dir / pid
    dest.mkdir(parents=True, exist_ok=True)
    for s in srcs:
        shutil.copy2(s, dest / s.name)


def judge_one(pid: str, deck: Path, family: str, split: str,
              probs_dir: Path = PROBS,
              evidence_dir: Path | None = None) -> dict:
    spec = ProblemSpec.from_dict(
        json.loads((probs_dir / pid / "spec.json").read_text()))
    deck = deck.resolve()  # solve 段以 cwd=tempdir 调 abaqus,相对路径
    # 会被解析到临时目录下(M4.6 实证:v1/v1.1 t01/t05 空 .sta 工件根因,
    # R0 24/24 突破后大规模现形;dc 段 run_datacheck 内部已 resolve)
    rec: dict = {"id": pid, "family": family, "split": split}
    text = deck.read_text(encoding="utf-8", errors="replace")
    try:
        ir = parse_inp(text=text)
    except Exception as exc:  # noqa: BLE001 — 评分面宽拦：坏 deck 记 stage 不炸批
        return rec | {"stage": "r0", "r0_passed": False, "ok": False,
                      "r0_violations": [f"parse_error: {exc!r}"[:200]]}
    r0 = check_spec_physical(text, ir, spec)
    rec.update(stage="r0", r0_passed=r0.passed,
               r0_violations=[str(v) for v in r0.violations],
               advisory=r0.advisory, ok=r0.passed)
    if not r0.passed:
        return rec

    pn, src = probe_node(text, ir)
    rec.update(probe_node=pn, probe_source=src)
    if pn is None:
        return rec | {"ok": False, "error": "no probe node",
                      "dc_ok": False, "solve_ok": False}
    probe_out = replace(spec.outputs[0], node=pn)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"j-{pid}-") as wd:
        wdp = Path(wd)
        try:
            dc = run_datacheck(deck, wd, abaqus=abaqus_cmd(), job="m45")
            rec["dc_ok"] = dc.passed
            if not dc.passed:
                return rec | {"ok": False, "dc_errors": dc.errors[:2]}
            subprocess.run([abaqus_cmd(), "job=m45", f"input={deck}", "interactive"],
                           cwd=wd, capture_output=True, timeout=300,
                           stdin=subprocess.DEVNULL)
            sta = (wdp / "m45.sta").read_text(errors="replace") if (wdp / "m45.sta").exists() else ""
            dat = (wdp / "m45.dat").read_text(errors="replace") if (wdp / "m45.dat").exists() else ""
            res = r2_verdict(wdp / "m45.odb", sta, dat, [probe_out])
            rec.update(solve_ok=res.passed, r2_failures=res.failures[:3],
                       judge_wall_s=round(time.monotonic() - t0, 1))
            for k, v in res.values.items():
                rec["rel_err_pct"] = round(v["rel_err_pct"], 3)
        finally:
            _keep_evidence(wdp, evidence_dir, pid)
    rec["ok"] = bool(rec.get("solve_ok"))
    return rec


def main() -> None:
    if os.environ.get("CAE_REWARD_REAL_SOLVER") != "1":
        sys.exit("拒绝运行：需 CAE_REWARD_REAL_SOLVER=1（会烧 license token）")
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", type=Path, required=True, help="含 <pid>.inp 的目录")
    ap.add_argument("--out", type=Path, required=True, help="结果 json 输出路径")
    ap.add_argument("--machine", required=True, help="执行节点标识，写入结果的 machine 字段")
    ap.add_argument("--run", default="", help="评测 run 标识（对应 manifest.run_id）")
    ap.add_argument("--model", default="", help="deck 生成模型标识（透传自 manifest）")
    ap.add_argument("--probs", default="", help="题集目录（默认 cases/problems；"
                    "M4.6 泛化观察列传 cases/problems-b2）")
    ap.add_argument("--no-evidence", dest="evidence", action="store_false",
                    default=True, help="关闭求解工件留档（默认开，M5 §2.3："
                    "evidence/<pid>/{.sta,.dat,.odb}，≈260KB/题）")
    ap.add_argument("--evidence-dir", type=Path, default=None,
                    help="证据根目录（默认 <out 目录>/evidence）")
    args = ap.parse_args()
    probs_dir = Path(args.probs) if args.probs else PROBS
    evidence_dir = (args.evidence_dir or args.out.parent / "evidence") \
        if args.evidence else None

    manifest = json.loads((probs_dir / "MANIFEST.json").read_text())
    meta = {p["id"]: (p["family"], p["split"]) for p in manifest["problems"]}
    decks = sorted(args.decks.glob("*.inp"))
    results = []
    for deck in decks:
        pid = deck.stem
        if pid not in meta:
            print(f"[skip] {pid}：不在 batch1 题集", flush=True)
            continue
        family, split = meta[pid]
        rec = judge_one(pid, deck, family, split, probs_dir,
                        evidence_dir=evidence_dir)
        results.append(rec)
        print(f"{'PASS' if rec.get('ok') else 'FAIL'} {pid} stage={rec.get('stage')} "
              f"rel_err={rec.get('rel_err_pct', 'n/a')}", flush=True)

    summary = {
        "run_id": args.run, "model": args.model, "machine": args.machine,
        "evidence_dir": str(evidence_dir) if evidence_dir else None,
        "total": len(results),
        "r0_passed": sum(1 for r in results if r.get("r0_passed")),
        "dc_passed": sum(1 for r in results if r.get("dc_ok")),
        "solve_passed": sum(1 for r in results if r.get("solve_ok")),
        "by_split": {s: {"pass": sum(1 for r in results if r["split"] == s and r.get("ok")),
                         "total": sum(1 for r in results if r["split"] == s)}
                     for s in ("train", "heldout")},
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

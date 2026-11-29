#!/usr/bin/env python3
"""M4.6 纠错式轨迹采集(spec §4.4/§4.5):dc 败题的最小修正采集。

两源共用"题面+dc 错误反馈 → glm-5.3 最小修正 → 全过准入(R0+dc+solve+R2)":
- --source batch2:m4-b2 首轮 dc 败题(t01/t08 型),题集=problems-b2
- --source dcfix10:v1.2 rp1.05 列 10 副 R0 过/dc 败 deck(批 1 题),
  拒绝采样式修复示范——同题"错→对"对照入训
产物:m4-b2-frontier-dcfix/{decks,raw}/ + cases/problems*/results/…-dcfix.json
环境:ZHIPU_API_KEY 与 ABAQUS_CMD;CAE_REWARD_REAL_SOLVER=1 才烧 license 验证。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from cae_gym.llm import api_key, call_glm, extract_deck  # noqa: E402
from cae_gym.prompts import PARAMS, render_prompt, render_feedback  # noqa: E402
from cae_reward import ProblemSpec, parse_inp, r2_verdict, run_datacheck  # noqa: E402
from cae_reward.r0_physical import check_spec_physical, probe_node  # noqa: E402

MODEL = "glm-5.3"
TEMPERATURE = 0.6
from cae_gym.env import abaqus_cmd  # noqa: E402


def load_items(source: str) -> list[dict]:
    """返回 [{pid, deck_path, dc_errors, tag}]——待修正的 dc 败题。"""
    items = []
    if source == "batch2":
        res = json.loads((REPO / "cases/problems-b2/results/"
                          "m4-b2-frontier-zeroshot-glm53.json").read_text())
        for r in res["results"]:
            if r.get("r0_passed") and not r.get("dc_ok") and r.get("dc_errors"):
                items.append(dict(pid=r["id"],
                                  deck=REPO / "m4-b2-frontier/decks" / f"{r['id']}.inp",
                                  dc_errors=r["dc_errors"], probs="problems-b2"))
    elif source == "dcfix10":
        ev = json.loads((REPO / "data/m45/c1-sft-v11-ckpt27-rp105/"
                         "eval-host-a.json").read_text())
        for r in ev["results"]:
            if r.get("r0_passed") and r.get("dc_ok") is False and r.get("dc_errors"):
                items.append(dict(pid=r["id"],
                                  deck=REPO / "data/m45/c1-sft-v11-ckpt27-rp105/decks"
                                      / f"{r['id']}.inp",
                                  dc_errors=r["dc_errors"], probs="problems"))
    else:
        raise SystemExit(f"unknown source {source}")
    return items


def correct_one(item: dict, key: str, work: Path) -> dict:
    pid = item["pid"]
    probs = REPO / "cases" / item["probs"]
    spec = ProblemSpec.from_dict(json.loads((probs / pid / "spec.json").read_text()))
    original = item["deck"].read_text(encoding="utf-8", errors="replace")

    fb = render_feedback(dc=SimpleNamespace(errors=item["dc_errors"]))
    prompt = (render_prompt(pid, PARAMS[pid])
              + "\n\nYour previous attempt and its solver diagnosis follow.\n\n"
              + fb)
    t0 = time.monotonic()
    resp = call_glm(prompt, key, model=MODEL, temperature=TEMPERATURE,
                    max_tokens=16384)
    content = resp["choices"][0]["message"].get("content") or ""
    (work / "raw").mkdir(parents=True, exist_ok=True)
    (work / "raw" / f"{pid}.json").write_text(json.dumps({
        "pid": pid, "content": content,
        "finish": resp["choices"][0].get("finish_reason"),
        "usage": resp.get("usage", {}),
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    rec = {"id": pid, "api_wall_s": round(time.monotonic() - t0, 1),
           "source": item["probs"], "ok": False}
    deck = extract_deck(content)
    if not deck:
        return rec | {"stage": "extract", "error": "no deck"}
    (work / "decks").mkdir(parents=True, exist_ok=True)
    dpath = work / "decks" / f"{pid}.inp"
    dpath.write_text(deck, encoding="utf-8")

    r0 = check_spec_physical(deck, parse_inp(text=deck), spec)
    rec.update(stage="r0", r0_passed=r0.passed,
               r0_violations=[str(v) for v in r0.violations])
    if not r0.passed:
        return rec

    out0 = spec.outputs[0]
    pn, _src = probe_node(deck, parse_inp(text=deck))
    if pn is None:
        return rec | {"error": "no probe node"}
    probe_out = replace(out0, node=pn)
    with tempfile.TemporaryDirectory(prefix=f"fx-{pid}-") as wd:
        dc = run_datacheck(dpath, wd, abaqus=abaqus_cmd(), job="m4")
        rec["dc_ok"] = dc.passed
        if not dc.passed:
            rec["dc_errors"] = dc.errors[:2]
            return rec
        subprocess.run([abaqus_cmd(), "job=m4", f"input={dpath}", "interactive"],
                       cwd=wd, capture_output=True, timeout=300,
                       stdin=subprocess.DEVNULL)
        wdp = Path(wd)
        sta = (wdp / "m4.sta").read_text(errors="replace") if (wdp / "m4.sta").exists() else ""
        dat = (wdp / "m4.dat").read_text(errors="replace") if (wdp / "m4.dat").exists() else ""
        res = r2_verdict(wdp / "m4.odb", sta, dat, [probe_out])
        rec.update(solve_ok=res.passed, r2_failures=res.failures[:3])
        for _k, v in res.values.items():
            rec["rel_err_pct"] = round(v["rel_err_pct"], 3)
    rec["ok"] = bool(rec.get("solve_ok"))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["batch2", "dcfix10"])
    args = ap.parse_args()
    if os.environ.get("CAE_REWARD_REAL_SOLVER") != "1":
        sys.exit("拒绝运行：需 CAE_REWARD_REAL_SOLVER=1（修正验证烧 license token）")

    items = load_items(args.source)
    print(f"[dcfix:{args.source}] 待修正 {len(items)} 题: "
          f"{[i['pid'] for i in items]}", flush=True)
    key = api_key()
    work = REPO / "m4-b2-frontier-dcfix" / args.source
    results = []
    for item in items:
        rec = correct_one(item, key, work)
        results.append(rec)
        print(f"  {rec['id']} stage={rec.get('stage')} ok={rec.get('ok')} "
              f"dc={rec.get('dc_ok')} solve={rec.get('solve_ok')} "
              f"rel_err={rec.get('rel_err_pct')}", flush=True)

    probs_dir = "problems-b2" if args.source == "batch2" else "problems"
    summary = {"model": MODEL, "temperature": TEMPERATURE,
               "source": args.source, "total": len(results),
               "ok": sum(1 for r in results if r.get("ok")),
               "results": results}
    out = REPO / "cases" / probs_dir / "results" / \
        f"dcfix-{args.source}-glm53.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

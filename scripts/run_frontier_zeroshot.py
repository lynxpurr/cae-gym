"""M4 前沿 zero-shot 臂：glm-5.3 对 batch1 24 题从零写 deck（两段式）。

段一（API，无 license）：渲染 prompt → glm-5.3 → 提取 deck → R0-physical。
段二（真求解，烧 license）：CAE_REWARD_REAL_SOLVER=1 时 datacheck+solve+R2
（输出节点 = deck 自声明的 PROBE 节点，物理核对身份无关）。

prompt/调用/提取已迁 cae_gym 共用（gym 骨架波）。
环境：ZHIPU_API_KEY；ABAQUS_CMD 必填（本仓不提供默认安装路径）。
产物：m4-frontier/{decks,raw}/ + cases/problems/results/m4-frontier-zeroshot-glm53.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cae_gym.llm import api_key, call_glm, extract_deck  # noqa: E402
from cae_gym.prompts import PARAMS, render_prompt  # noqa: E402
from cae_reward import ProblemSpec, parse_inp, r2_verdict, run_datacheck  # noqa: E402
from cae_reward.r0_physical import check_spec_physical, probe_node  # noqa: E402

MODEL = "glm-5.3"
TEMPERATURE = 0.6
MAX_TOKENS = 16384
WORKERS = 6
from cae_gym.env import abaqus_cmd  # noqa: E402
PROBS = REPO / "cases" / "problems"
WORK = REPO / "m4-frontier"


def run_one(pid: str, key: str) -> dict:
    p = PARAMS[pid]
    spec = ProblemSpec.from_dict(json.loads((PROBS / pid / "spec.json").read_text()))
    t0 = time.monotonic()
    try:
        resp = call_glm(render_prompt(pid, p), key, model=MODEL,
                        temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
    except Exception as e:  # noqa: BLE001
        return {"id": pid, "family": p["fn"], "stage": "api", "ok": False,
                "error": repr(e)[:200]}
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    rec = {"id": pid, "family": p["fn"],
           "usage": resp.get("usage", {}),
           "api_wall_s": round(time.monotonic() - t0, 1)}
    (WORK / "raw").mkdir(parents=True, exist_ok=True)
    (WORK / "raw" / f"{pid}.json").write_text(json.dumps({
        "content": content,
        "reasoning_head": (msg.get("reasoning_content") or "")[:2000],
        "usage": resp.get("usage", {}),
        "finish": resp["choices"][0].get("finish_reason"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    deck = extract_deck(content)
    if not deck:
        rec.update(stage="extract", ok=False, error="no deck block in response")
        return rec
    (WORK / "decks").mkdir(parents=True, exist_ok=True)
    (WORK / "decks" / f"{pid}.inp").write_text(deck, encoding="utf-8")

    ir = parse_inp(text=deck)
    r0 = check_spec_physical(deck, ir, spec)
    rec.update(stage="r0",
               r0_passed=r0.passed,
               r0_violations=[str(v) for v in r0.violations],
               advisory=r0.advisory,
               probe_node=r0.probe_node, probe_source=r0.probe_source,
               ok=r0.passed)
    return rec


def verify_deck(pid: str, rec: dict) -> dict:
    spec = ProblemSpec.from_dict(json.loads((PROBS / pid / "spec.json").read_text()))
    deck = (WORK / "decks" / f"{pid}.inp").resolve()
    out0 = spec.outputs[0]
    ir = parse_inp(path=deck)
    pn, _src = probe_node(deck.read_text(), ir)
    if pn is None:
        rec.update(dc_ok=False, solve_ok=False, ok=False, error="no probe node")
        return rec
    probe_out = replace(out0, node=pn)
    with tempfile.TemporaryDirectory(prefix=f"m4-{pid}-") as wd:
        dc = run_datacheck(deck, wd, abaqus=abaqus_cmd(), job="m4")
        rec["dc_ok"] = dc.passed
        if not dc.passed:
            rec["dc_errors"] = dc.errors[:2]
            rec["ok"] = False
            return rec
        subprocess.run([abaqus_cmd(), "job=m4", f"input={deck}", "interactive"],
                       cwd=wd, capture_output=True, timeout=300,
                       stdin=subprocess.DEVNULL)
        wd = Path(wd)
        sta = (wd / "m4.sta").read_text(errors="replace") if (wd / "m4.sta").exists() else ""
        dat = (wd / "m4.dat").read_text(errors="replace") if (wd / "m4.dat").exists() else ""
        res = r2_verdict(wd / "m4.odb", sta, dat, [probe_out])
        rec["solve_ok"] = res.passed
        # ok=全准入 R0∧solve(修复:M4.6 实证曾停在 R0;b2-x04-v2 型
        # R0 误算而物理对的 deck 不入 ok——R0 解析盲区另行记录)
        rec["ok"] = bool(rec.get("r0_passed")) and res.passed
        rec["r2_failures"] = res.failures[:3]
        for k, v in res.values.items():
            rec["rel_err_pct"] = round(v["rel_err_pct"], 3)
    return rec


def deck_from_this_run(rec: dict) -> bool:
    """这条记录的 deck 是不是本次运行写出的。

    run_one 写出 deck 之后才把 stage 置为 r0。不能用"文件存不存在"判断：目录里可能留着上一轮或
    仓里自带的 deck，模型调用失败时它们会被当成本次产物送去求解（烧 license），摘要也会多计。
    """
    return rec.get("stage") == "r0"


def main() -> None:
    global PROBS, WORK
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="batch1", choices=["batch1", "batch2"],
                    help="batch2=M4.6 采集(problems-b2/m4-b2-frontier)")
    ap.add_argument("--limit", type=int, default=0, help="冒烟:只跑前 N 题")
    ap.add_argument("--run-suffix", default="",
                    help="变体采集轮后缀(空=首轮):WORK/results 加后缀,heldout 不入训")
    ap.add_argument("--only-train", action="store_true",
                    help="只跑 MANIFEST split=train 的题(变体轮用)")
    args = ap.parse_args()
    out_name = "m4-frontier-zeroshot-glm53.json"
    if args.tag == "batch2":
        PROBS = REPO / "cases" / "problems-b2"
        WORK = REPO / "m4-b2-frontier"
        out_name = "m4-b2-frontier-zeroshot-glm53.json"
    if args.run_suffix:
        WORK = Path(str(WORK) + "-" + args.run_suffix)
        out_name = out_name.replace(".json", f"-{args.run_suffix}.json")
    key = api_key()
    manifest = json.loads((PROBS / "MANIFEST.json").read_text())
    pids = [p["id"] for p in manifest["problems"]]
    if args.only_train:
        pids = [p["id"] for p in manifest["problems"] if p["split"] == "train"]
    if args.limit:
        pids = pids[:args.limit]

    print(f"[1/2] glm-5.3 zero-shot x{len(pids)} (workers={WORKERS})...", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        results = list(ex.map(lambda pid: run_one(pid, key), pids))
    for r in results:
        print(f"  {r['id']} stage={r.get('stage')} ok={r.get('ok')} "
              f"{('' if r.get('ok') else r.get('error', ''))[:80]} "
              f"{r.get('r0_violations', [''])[:1]}", flush=True)

    if os.environ.get("CAE_REWARD_REAL_SOLVER") == "1":
        print("[2/2] 真求解验证（烧 license）...", flush=True)
        for r in results:
            if deck_from_this_run(r):
                verify_deck(r["id"], r)
                print(f"  {r['id']} dc={r.get('dc_ok')} solve={r.get('solve_ok')} "
                      f"rel_err={r.get('rel_err_pct')}", flush=True)

    summary = {
        "model": MODEL, "temperature": TEMPERATURE,
        "total": len(results),
        "decks_extracted": sum(1 for r in results if deck_from_this_run(r)),
        "r0_passed": sum(1 for r in results if r.get("r0_passed")),
        "dc_passed": sum(1 for r in results if r.get("dc_ok")),
        "solve_passed": sum(1 for r in results if r.get("solve_ok")),
        "results": results,
    }
    out = PROBS / "results" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

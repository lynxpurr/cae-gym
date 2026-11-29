#!/usr/bin/env python3
"""M4.5 v1.1 解码侧排查探针(诊断件,非评测件)。

目的:11 副重复环样本在改变解码参数后是否破环——训练/推理解码域
错配假设的靶向验证(教师轨迹=A/B 臂 tp0.6 生成,eval-protocol 已
记录;C 臂推理=tp0)。零 license:只推理+文本分析,不过求解器,不入
判分冻结面。结果入 spec 留痕,为 v1.2(7B)解码参数校准提供依据。

用法(独立 venv,同 run_m45_infer):
  .venv-vllm/bin/python scripts/probe_decode_v11.py \
    [--pids b1-c03,b1-s01,b1-t04,b1-x01,b1-x02]
    [--conditions rp1.05,tp0.6] [--adapters output/m45-sft-v11/run-lora-e5/checkpoint-27]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from cae_gym.prompts import PARAMS, render_prompt  # noqa: E402

def _model_default() -> str:
    """基座模型目录：只认环境变量 MODEL，本仓不内置任何本地路径。"""
    model = os.environ.get("MODEL")
    if not model:
        sys.exit("需设环境变量 MODEL 指向本地基座模型目录（或用 --model 传入）")
    return model
SEED = 20261006
MAX_NEW_TOKENS = 16384
MAX_MODEL_LEN = 24576
CONDITIONS = {
    "rp1.05": dict(temperature=0.0, repetition_penalty=1.05),
    "rp1.1": dict(temperature=0.0, repetition_penalty=1.1),
    "tp0.6": dict(temperature=0.6),
}
PROBE_RE = re.compile(r"^\*\*\s*PROBE\s+(\d+)\s*$", re.M | re.I)


def load_nonzero(text: str) -> bool:
    lines = [l.strip() for l in text.splitlines()]
    for i, l in enumerate(lines):
        u = l.upper()
        if u.startswith(("*CLOAD", "*DLOAD", "*DSLOAD")):
            for j in range(i + 1, min(i + 8, len(lines))):
                d2 = lines[j].strip()
                if not d2 or d2.startswith("**"):
                    continue
                if d2.startswith("*"):
                    break
                try:
                    vals = [float(x) for x in d2.replace(",", " ").split()]
                    if any(v != 0 for v in vals[1:]):
                        return True
                except ValueError:
                    pass
    return False


def loop_detected(text: str) -> bool:
    tail = text[-100:]
    return text.count(tail[:60]) >= 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pids", default="b1-c03,b1-s01,b1-t04,b1-x01,b1-x02")
    ap.add_argument("--conditions", default="rp1.05,tp0.6",
                    help=f"逗号分隔,可选 {sorted(CONDITIONS)}")
    ap.add_argument("--adapters", default="output/m45-sft-v11/run-lora-e5/checkpoint-27")
    ap.add_argument("--out", default="data/m45/c1-sft-v11-ckpt27-decodeprobe")
    args = ap.parse_args()
    pids = [p.strip() for p in args.pids.split(",") if p.strip()]
    conds = [(c.strip(), CONDITIONS[c.strip()]) for c in args.conditions.split(",")]

    out_dir = REPO / args.out
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    import vllm
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(model=_model_default(), dtype="bfloat16", seed=SEED,
              max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.90,
              enforce_eager=True,  # 同 run_m45_infer:没有 nvcc 时绕过 JIT warmup
              enable_lora=True, max_lora_rank=16)
    lora = LoRARequest("m45-sft", 1, str((REPO / args.adapters).resolve()))

    summary = []
    for name, kw in conds:
        sp = SamplingParams(max_tokens=MAX_NEW_TOKENS, seed=SEED, **kw)
        messages = [[{"role": "user", "content": render_prompt(p, PARAMS[p])}]
                    for p in pids]
        t0 = time.monotonic()
        outs = llm.chat(messages=messages, sampling_params=sp,
                        lora_request=lora, use_tqdm=False)
        wall = time.monotonic() - t0
        rows = []
        for pid, out in zip(pids, outs):
            text = out.outputs[0].text
            fin = out.outputs[0].finish_reason
            ntok = len(out.outputs[0].token_ids)
            (out_dir / "raw" / f"{name}-{pid}.json").write_text(json.dumps(
                {"cond": name, "pid": pid, "content": text, "finish": fin,
                 "completion_tokens": ntok, "params": kw}, ensure_ascii=False,
                indent=1), encoding="utf-8")
            rows.append({"pid": pid, "finish": fin, "tokens": ntok,
                         "loop": loop_detected(text),
                         "probe_raw": bool(PROBE_RE.search(text)),
                         "load_nonzero": load_nonzero(text)})
        broken = sum(1 for r in rows if not r["loop"])
        summary.append({"condition": name, "params": kw, "wall_s": round(wall, 1),
                        "loops_broken": f"{broken}/{len(rows)}", "rows": rows})
        print(f"[{name}] 破环 {broken}/{len(rows)} (wall {wall:.0f}s)", flush=True)
        for r in rows:
            print(f"  {r['pid']}: fin={r['finish']} tok={r['tokens']} "
                  f"loop={int(r['loop'])} P={int(r['probe_raw'])} "
                  f"L={int(r['load_nonzero'])}", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(
        {"adapters": args.adapters, "seed": SEED,
         "framework": f"vllm {vllm.__version__} (py{platform.python_version()})",
         "baseline_ref": "c1-sft-v11-ckpt27 (tp0, loops 11/24)",
         "conditions": summary}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    print(json.dumps({"out": str(out_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

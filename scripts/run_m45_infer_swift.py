#!/usr/bin/env python3
"""M4.5 C 臂推理(swift infer 后端):QLoRA checkpoint 训练同源栈评测用。

v1.2 C1'' 专用:8B QLoRA 的 4-bit 基座+LoRA 无法用 vLLM 服务(bf16
16.4GB>16GB 显存,vLLM 不支持 bnb 动态量化),走 swift infer
transformers 后端——评测协议允许双后端,framework 如实
记 manifest;此路径=训练同源量化栈,无 bf16 挂载失配。

用法:.venv/bin/python scripts/run_m45_infer_swift.py \
  --adapters output/m45-sft-v12/run-qlora-e5/checkpoint-18 \
  --run-id c1-sft-v12-ckpt18-rp105 --model <8B 路径> \
  --rep-penalty 1.05 --sft-dataset v11
"""
from __future__ import annotations

import argparse
import os
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from cae_gym.llm import extract_deck          # noqa: E402
from cae_gym.prompts import PARAMS, render_prompt  # noqa: E402

PROBS = REPO / "cases" / "problems"
SEED = 20261006
MAX_NEW_TOKENS = 16384


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["C1"], default="C1")
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", required=True, help="基座本地路径(8B)")
    ap.add_argument("--rep-penalty", type=float, required=True,
                    help="v1.2 §0 校准列(必填显式,防裸 tp0 误用)")
    ap.add_argument("--sft-dataset", choices=["v1", "v11"], default="v11")
    args = ap.parse_args()

    out_dir = REPO / "data" / "m45" / args.run_id
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "decks").mkdir(parents=True, exist_ok=True)

    manifest_problems = json.loads((PROBS / "MANIFEST.json").read_text())
    pids = [p["id"] for p in manifest_problems["problems"]]

    prompts_file = out_dir / "raw" / "prompts.jsonl"
    prompts_file.write_text("".join(
        json.dumps({"messages": [{"role": "user",
                                  "content": render_prompt(p, PARAMS[p])}]},
                   ensure_ascii=False) + "\n" for p in pids), encoding="utf-8")

    result_file = out_dir / "raw" / "swift-result.jsonl"
    if not result_file.exists():
        cmd = [str(REPO / ".venv-swift/bin/swift"), "infer",
               "--model", str(Path(args.model).resolve()),
               "--adapters", str((REPO / args.adapters).resolve()),
               "--template", "qwen3", "--enable_thinking", "false",
               "--val_dataset", str(prompts_file),
               "--max_new_tokens", str(MAX_NEW_TOKENS),
               "--temperature", "0", "--seed", str(SEED),
               "--repetition_penalty", str(args.rep_penalty),
               "--load_data_args", "false",
               "--result_path", str(result_file)]
        print(f"[infer] swift infer {' '.join(cmd[-14:])}", flush=True)
        t0 = time.monotonic()
        subprocess.run(cmd, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[infer] wall {time.monotonic() - t0:.0f}s", flush=True)

    rows = [json.loads(ln) for ln in result_file.read_text().splitlines()
            if ln.strip()]
    assert len(rows) == len(pids), f"结果行数 {len(rows)} != 题数 {len(pids)}"

    def _loop_detected(text: str) -> bool:
        tail = text[-100:]
        return text.count(tail[:60]) >= 5

    n_deck = 0
    for pid, row in zip(pids, rows):
        text = row["response"]
        # swift 结果行无 finish 字段:重复环以文本检测代理(诊断口径)
        finish = "loop" if _loop_detected(text) else "stop"
        (out_dir / "raw" / f"{pid}.json").write_text(json.dumps({
            "pid": pid, "content": text, "finish": finish,
            "completion_chars": len(text),
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        deck = extract_deck(text)
        if deck:
            (out_dir / "decks" / f"{pid}.inp").write_text(deck, encoding="utf-8")
            n_deck += 1

    sft_dataset_info = {
        "v1": {"source_md5": "7f611dfe6dca8cd23ab47286e33e681b",
               "train": 88, "heldout": 10,
               "admission": "r0_pass AND r1_pass"},
        "v11": {"train": 133, "heldout": 10,
                "source_md5": "7f611dfe6dca8cd23ab47286e33e681b",
                "admission": "tutorial r0_pass AND r1_pass | trajectory "
                             "arm-ok/solved_round=1 + R0 复验硬门",
                "dataset_file": "m45-corpus/sft/train-v11.jsonl"},
    }[args.sft_dataset]
    # swift 版本探测:脚本在基础 .venv 跑(无 swift),从 swift venv 子进程取
    _v = subprocess.run(
        [str(REPO / ".venv-swift/bin/python"), "-c",
         'import importlib.metadata as im; print(im.version("ms-swift"))'],
        capture_output=True, text=True)
    swift_ver = _v.stdout.strip() or "unknown"
    manifest = {
        "run_id": args.run_id, "arm": args.arm,
        "model": Path(args.model).name, "model_path": str(args.model),
        "adapter": args.adapters,
        "sft_dataset": sft_dataset_info,
        "framework": f"ms-swift {swift_ver} transformers backend "
                     f"(py{platform.python_version()};QLoRA 训练同源栈)",
        "temperature": 0.0, "repetition_penalty": args.rep_penalty,
        "max_new_tokens": MAX_NEW_TOKENS, "seed": SEED,
        "note": "completion 为字符口径(swift infer 无逐题 token 计数)",
        "date": time.strftime("%Y-%m-%d"),
        "author_machine": os.environ.get("CAE_MACHINE", "host-a"),
        "problems": len(pids), "decks_extracted": n_deck,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()

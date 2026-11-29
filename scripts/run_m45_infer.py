#!/usr/bin/env python3
"""M4.5 C 臂推理:Qwen3-4B(-SFT LoRA)× batch1 24 题,vLLM 后端。

spec §4:temperature=0 / max_new_tokens 16384 / 题面 render_prompt(A 臂
同源)/ deck 提取 extract_deck(围栏,A 臂同规则)。产物按评测结果 schema 落
data/m45/<run-id>/:raw/<pid>.json(全文+usage+框架标识)、decks/<pid>.inp、
manifest.json(framework+版本+seed+adapter 标识,评测口径冻结纪律)。

用法(独立 venv:vllm 锁 torch 2.13,与 swift 栈隔离——spec §8 留痕):
  .venv-vllm/bin/python scripts/run_m45_infer.py --arm C0 --run-id c0-baseline-vllm
  .venv-vllm/bin/python scripts/run_m45_infer.py --arm C1 \
      --adapters output/m45-sft-v1/run-lora-e5/checkpoint-NN --run-id c1-sft-v1-ckptNN
"""

from __future__ import annotations

import argparse
import os
import json
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from cae_gym.llm import extract_deck          # noqa: E402
from cae_gym.prompts import PARAMS, render_prompt  # noqa: E402

def _model_default() -> str:
    """基座模型目录：只认环境变量 MODEL，本仓不内置任何本地路径。"""
    model = os.environ.get("MODEL")
    if not model:
        sys.exit("需设环境变量 MODEL 指向本地基座模型目录（或用 --model 传入）")
    return model
PROBS = REPO / "cases" / "problems"
SEED = 20261006
MAX_NEW_TOKENS = 16384
MAX_MODEL_LEN = 24576


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["C0", "C1"], required=True)
    ap.add_argument("--adapters", default="", help="C1: LoRA checkpoint 路径")
    ap.add_argument("--run-id", required=True, help="data/m45/<run-id>")
    ap.add_argument("--sft-dataset", choices=["v1", "v11", "v13"], default="v1",
                    help="manifest 语料留痕口径(v1.3 用 v13;不影响判分面)")
    ap.add_argument("--probs", default="",
                    help="题集目录(默认 cases/problems;泛化观察列"
                    "传 cases/problems-b2)")
    ap.add_argument("--split-filter", choices=["all", "train", "heldout"],
                    default="all", help="按 MANIFEST split 过滤题(泛化列用 heldout)")
    ap.add_argument("--rep-penalty", type=float, default=None,
                    help="解码校准列 repetition_penalty(v1.2 spec §0;"
                         "默认 None=冻结面 tp0 行为不变)")
    ap.add_argument("--model", default=_model_default(),
                      help="基座本地路径(默认取环境变量 MODEL;v1.2 8B 必传)")
    ap.add_argument("--no-thinking", action="store_true",
                    help="8B 原始版非思考模式:chat_template_kwargs "
                         "enable_thinking=False(对齐 qwen3 模板训练渲染)")
    args = ap.parse_args()
    if args.arm == "C1" and not args.adapters:
        sys.exit("C1 需要 --adapters")

    out_dir = REPO / "data" / "m45" / args.run_id
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "decks").mkdir(parents=True, exist_ok=True)

    import vllm
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    probs_dir = Path(args.probs) if args.probs else PROBS
    manifest_problems = json.loads((probs_dir / "MANIFEST.json").read_text())
    _pp = manifest_problems["problems"]
    if args.split_filter != "all":
        _pp = [p for p in _pp if p["split"] == args.split_filter]
    pids = [p["id"] for p in _pp]

    llm_kwargs = dict(
        model=str(Path(args.model).resolve()), dtype="bfloat16", seed=SEED,
        max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.90,
        # vllm 0.31 的 JIT warmup 要 nvcc(系统 CUDA toolkit);没有 nvcc 时用 enforce_eager
        # 绕过编译段(开发时即如此);评测 24 题吞吐不敏感
        enforce_eager=True,
    )
    lora = None
    if args.arm == "C1":
        llm_kwargs |= dict(enable_lora=True, max_lora_rank=16)
        lora = LoRARequest("m45-sft", 1, str(Path(args.adapters).resolve()))
    llm = LLM(**llm_kwargs)
    sp_kwargs = {} if args.rep_penalty is None else \
        {"repetition_penalty": args.rep_penalty}
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS,
                        seed=SEED, **sp_kwargs)

    messages = [[{"role": "user", "content": render_prompt(pid, PARAMS[pid])}]
                for pid in pids]
    chat_kwargs = dict(messages=messages, sampling_params=sp,
                       use_tqdm=True)
    if args.no_thinking:
        chat_kwargs["chat_template_kwargs"] = {"enable_thinking": False}
    if lora is not None:
        chat_kwargs["lora_request"] = lora
    t0 = time.monotonic()
    outs = llm.chat(**chat_kwargs)
    wall = time.monotonic() - t0

    n_deck = 0
    for pid, out in zip(pids, outs):
        text = out.outputs[0].text
        comp = len(out.outputs[0].token_ids)
        prompt_toks = len(out.prompt_token_ids)
        finish = out.outputs[0].finish_reason
        (out_dir / "raw" / f"{pid}.json").write_text(json.dumps({
            "pid": pid, "content": text, "finish": finish,
            "prompt_tokens": prompt_toks, "completion_tokens": comp,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        deck = extract_deck(text)
        if deck:
            (out_dir / "decks" / f"{pid}.inp").write_text(deck, encoding="utf-8")
            n_deck += 1

    sft_dataset_info = {
        "v1": {"source_md5": "7f611dfe6dca8cd23ab47286e33e681b",
               "train": 88, "heldout": 10,
               "admission": "r0_pass AND r1_pass"},
        "v13": {"train": 268, "heldout": 10,
                "composition": "88 tutorial + 43 v11 traj(A 臂 ok 语义修正后) "
                               "+ 137 expansion(batch2 首轮+变体 v2-v6+纠错+"
                               "dcfix10;准入=R0∧solve,R0 硬门复验)",
                "dataset_file": "m45-corpus/sft/train-v13.jsonl",
                "manifest": "m45-corpus/sft/DATASET-v13.json"},
        "v11": {"train": 133, "heldout": 10,
                "source_md5": "7f611dfe6dca8cd23ab47286e33e681b",
                "admission": "tutorial r0_pass AND r1_pass | trajectory arm-ok/"
                             "solved_round=1 + R0 纯函数复验硬门",
                "composition": "88 tutorial (source_md5 7f611dfe6dca8cd23ab47286e33e681b) "
                               "+ 45 trajectory (A 臂 ok 23 ∪ B 臂 solved_round=1 22, "
                               "并集 24/24 全覆盖)",
                "dataset_file": "m45-corpus/sft/train-v11.jsonl",
                "manifest": "m45-corpus/sft/DATASET-v11.json"},
    }[args.sft_dataset]
    manifest = {
        "run_id": args.run_id, "arm": args.arm,
        "model": Path(args.model).name, "model_path": str(args.model),
        "adapter": args.adapters or None,
        "sft_dataset": sft_dataset_info,
        "framework": f"vllm {vllm.__version__} (py{platform.python_version()})",
        "temperature": 0.0, "max_new_tokens": MAX_NEW_TOKENS, "seed": SEED,
        "repetition_penalty": args.rep_penalty,
        "date": time.strftime("%Y-%m-%d"),
        "author_machine": os.environ.get("CAE_MACHINE", "host-a"),
        "problems": len(pids), "decks_extracted": n_deck,
        "infer_wall_s": round(wall, 1),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()

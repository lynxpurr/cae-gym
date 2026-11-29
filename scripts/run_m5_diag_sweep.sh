#!/usr/bin/env bash
# M5 ③ 诊断线(外部模型复核建议):中途 checkpoint
# {4..32}×泛化 8 题复评,定位 b2-s06/b2-t02 翻转步数窗口。
# 口径=既有 genobs 同款(rp1.05/tp0/seed 20261006/vllm 0.31,判分面
# eval-frozen-3);ckpt32 已有(genobs-b2heldout-m5-ckpt32),不重跑。
# license 预算≈70 checkout(R0 段拦截不烧,按漏斗位置)。
set -uo pipefail
cd "$(dirname "$0")/.."

for CK in 4 8 12 16 20 24 28; do
  RID="genobs-b2heldout-m5-ckpt${CK}"
  echo "=== ckpt-${CK}: infer ==="
  .venv-vllm/bin/python scripts/run_m45_infer.py --arm C1 \
    --adapters "output/m5-grpo/first-run/run/checkpoint-${CK}" \
    --run-id "$RID" --sft-dataset v13 --rep-penalty 1.05 \
    --probs cases/problems-b2 --split-filter heldout 2>&1 | tail -1
  echo "=== ckpt-${CK}: judge ==="
  CAE_REWARD_REAL_SOLVER=1 .venv/bin/python scripts/judge_decks.py \
    --decks "data/m45/${RID}/decks" \
    --out "data/m45/${RID}/eval-host-a.json" \
    --machine host-a --run "$RID" \
    --model "Qwen3-4B+sft-v13-ckpt85+grpo-ckpt${CK}-rp1.05" \
    --probs cases/problems-b2 2>&1 | tail -2
done
echo "=== SWEEP DONE ==="

#!/usr/bin/env bash
# M5 GRPO 首轮（spec §4/§5：2 epoch × 16 题 × 8 generations = 256 rollouts；
# 求解均消耗真实 license checkout）。
#
# 配置=spec §4 起手配方 + 显存工程。首跑两次 OOM 实录(2026-10-08):
# ①step5 KV cache(生成块 16→8 修);②step12 logprob 段 fp32 logits
# 物化 2.32GiB 分配失败——completions 并不失控(max 1923 tok/零截断),
# 是 transformers 栈固有峰值。修=max_completion_length 4096→2048
# (spec §5 校准留痕:已见样本 100%<2048 零损失,防环语义保留,
# 最坏 logits 减半)。断点续跑:RESUME_FROM 环境变量传 checkpoint 路径。
set -uo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:?set MODEL to a local Qwen3-4B path}"
ADAPTERS=data/m45/sft-v13/best
DATASET=data/m5-grpo/grpo-16.jsonl
OUT=output/m5-grpo/first-run
mkdir -p "$OUT"

export CAE_REWARD_REAL_SOLVER=1   # 启用 ORM 插件（license 守卫）
export CAE_ORM_WORKERS=6          # AsyncORM 求解器并行（A 臂采集同语义）
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "== GPU 预检 =="
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader

GPU_CSV="$OUT/gpu-peak.csv"
( while true; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$GPU_CSV" 2>/dev/null
    sleep 0.5
  done ) & SAMPLER=$!

echo "== 首轮启动：grpo 16 题 ×8gen ×2 epoch =="
RESUME_ARGS=()
if [ -n "${RESUME_FROM:-}" ]; then
  RESUME_ARGS=(--resume_from_checkpoint "$RESUME_FROM")
  echo "== 断点续跑自 ${RESUME_FROM} =="
fi
.venv-swift/bin/swift rlhf \
  --model "$MODEL" \
  --adapters "$ADAPTERS" \
  --dataset "$DATASET" \
  --template qwen3_nothinking \
  --rlhf_type grpo \
  --external_plugins plugins/cae_orm.py \
  --reward_funcs CaeDeckReward \
  --torch_dtype bfloat16 \
  --max_completion_length 2048 \
  --num_generations 8 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --gradient_checkpointing true \
  --learning_rate 1e-6 \
  --beta 0.04 \
  --num_train_epochs 2 \
  --logging_steps 1 \
  --save_strategy steps \
  --save_steps 4 \
  --save_only_model true \
  --seed 20261008 \
  --report_to none \
  --add_version false \
  --output_dir "$OUT/run" \
  "${RESUME_ARGS[@]}" \
  2>&1 | tee "$OUT/console.log"
RC=${PIPESTATUS[0]}

kill $SAMPLER 2>/dev/null || true
sleep 1
echo "== 峰值显存 =="
sort -n "$GPU_CSV" | tail -1 | awk '{print $1" MiB (peak)"}'
echo "== orm-metrics 尾行 =="
tail -5 data/m5-grpo/orm-metrics.jsonl 2>/dev/null
echo "== checkpoints =="
ls -d "$OUT"/run/checkpoint-* 2>/dev/null || echo "MISSING CHECKPOINT"
echo "== verdict: RC=$RC ==" | tee -a "$OUT/verdict.txt"
exit $RC

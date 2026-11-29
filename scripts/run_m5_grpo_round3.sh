#!/usr/bin/env bash
# M5 GRPO 第三轮=中庸超参追增益线(第二轮双机对账全绿后推进):lr 回首轮值 1e-6+beta 维持第二轮值
# 0.08——两轮已标定:激进 lr 拿 +2(r1),加倍 beta 兜住退化(r2),
# 中庸组合为最可能命中增益线(≥22/24)的点。
#
# 与第二轮差异(两项,其余沿已修配置):
#   --learning_rate 1e-6(5e-7 回升)
#   --adapters data/m45/m5-r2/best(r2-ckpt96=第二轮双机对账全绿件,续训起点)
# 基线锚不变(ckpt85@promptv2:C1 20/24/泛化 3/8);增益线判据 vs 22/24
# 或泛化 ≥7/8;惩戒线判读沿用(dof6 已修,零 boundary 违规为底线)。
# license 预算留痕:768 rollouts→ORM ≈1100 checkout 级(r2 实测同量级)。
set -uo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:?set MODEL to a local Qwen3-4B path}"
ADAPTERS=data/m45/m5-r2/best
DATASET=data/m5-grpo/grpo-48.jsonl
OUT=output/m5-grpo/round3
mkdir -p "$OUT"

export CAE_REWARD_REAL_SOLVER=1
export CAE_ORM_WORKERS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "== GPU 预检 =="
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader

GPU_CSV="$OUT/gpu-peak.csv"
( while true; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$GPU_CSV" 2>/dev/null
    sleep 0.5
  done ) & SAMPLER=$!

echo "== 第三轮启动:grpo 48 题 ×8gen ×2 epoch(中庸超参 r3)== "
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
  --beta 0.08 \
  --num_train_epochs 2 \
  --logging_steps 1 \
  --save_strategy steps \
  --save_steps 4 \
  --save_only_model true \
  --seed 20261011 \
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
tail -3 data/m5-grpo/orm-metrics.jsonl 2>/dev/null
echo "== checkpoints =="
ls -d "$OUT"/run/checkpoint-* 2>/dev/null || echo "MISSING CHECKPOINT"
echo "== verdict: RC=$RC ==" | tee -a "$OUT/verdict.txt"
exit $RC

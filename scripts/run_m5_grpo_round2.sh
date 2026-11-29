#!/usr/bin/env bash
# M5 GRPO 第二轮=C 处置(外部模型复核建议的组合):
# 题面修(dof6 规则可见)后,保守超参扩量全 48 题。
#
# 与首轮差异(三项,其余沿首轮已修配置):
#   --dataset grpo-48(48 题=batch1 24+b2-train 24,题面修后生成)
#   --learning_rate 5e-7(减半)/--beta 0.08(加倍)——复核建议的首选杠杆
#   --adapters data/m45/sft-v13/best(ckpt85 干净起点,不继承 ckpt32
#     的同窗退化;增益在 12-32 窗口可重建)
# 基线锚(题面变更→重跑,eval-protocol 纪律):ckpt85@新题面
#   C1 20/24(c1-sft-v13-ckpt85-rp105-promptv2)/泛化 3/8
#   (genobs-b2heldout-v13-ckpt85-promptv2;含 vllm 批内数值敏感放大,
#   t02 翻转系批组成变化非题面——留痕)
# license 预算留痕:48 题×8 gen×2 epoch=768 rollouts→ORM ≈1243
#   checkout(R0 过率~0.85/dc 过率~0.9 外推);+基线重跑 65 已花;
#   崩溃风险已由首轮三修收敛(生成块 8/completion 2048/解析器守卫)。
set -uo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:?set MODEL to a local Qwen3-4B path}"
ADAPTERS=data/m45/sft-v13/best
DATASET=data/m5-grpo/grpo-48.jsonl
OUT=output/m5-grpo/round2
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

echo "== 第二轮启动:grpo 48 题 ×8gen ×2 epoch(保守超参)== "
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
  --learning_rate 5e-7 \
  --beta 0.08 \
  --num_train_epochs 2 \
  --logging_steps 1 \
  --save_strategy steps \
  --save_steps 4 \
  --save_only_model true \
  --seed 20261010 \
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

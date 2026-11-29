#!/usr/bin/env bash
# M5 GRPO 冒烟（spec §5 冒烟线：1 步跑通+显存留痕）。
#
# 形态：2 题（b1-c01 通过面 + b1-t04 dc 败面）× num_generations 2 = 4
# rollouts；预期 license ≈2×(dc+solve)+2×dc ≈6 checkout（冒烟经济口径）。
# 冷启动=--adapters data/m45/sft-v13/best（LoRA 续训；PEFT 下 ref=基座
# 权重 adapter 关闭，免第二份模型显存）。
# vLLM rollout 先验（swift 栈内兼容层，与 .venv-vllm 无关）：colocate
# 模式+低显存占比；不兼容自动回落 transformers rollout（第二段，留痕）。
# 产物：output/m5-grpo/smoke/（日志+峰值显存+orm-metrics 快照）。
set -uo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:?set MODEL to a local Qwen3-4B path}"
ADAPTERS=data/m45/sft-v13/best
DATASET=data/m5-grpo/grpo-smoke.jsonl
OUT=output/m5-grpo/smoke
mkdir -p "$OUT"

export CAE_REWARD_REAL_SOLVER=1   # 启用 ORM 插件（license 守卫）
export CAE_ORM_WORKERS=2          # 冒烟 4 rollouts，并发 2 足够
# 16GB 显存工程（首轮实测 OOM 修）：梯度检查点+分片分配器+micro-batch 拆分
# （per_device 2×accum 2=有效 4 不变，num_generations 2 仍整除）
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "== GPU 预检 =="
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader

# 峰值显存采样（0.5s 间隔；stop 后取最大值）
GPU_CSV="$OUT/gpu-peak.csv"
( while true; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$GPU_CSV" 2>/dev/null
    sleep 0.5
  done ) & SAMPLER=$!

COMMON_ARGS=(
  --model "$MODEL"
  --adapters "$ADAPTERS"
  --dataset "$DATASET"
  --template qwen3_nothinking
  --rlhf_type grpo
  --external_plugins plugins/cae_orm.py
  --reward_funcs CaeDeckReward
  --torch_dtype bfloat16
  --max_completion_length 4096
  --num_generations 2
  --per_device_train_batch_size 2
  --gradient_accumulation_steps 2
  --gradient_checkpointing true
  --learning_rate 1e-6
  --beta 0.04
  --max_steps 1
  --logging_steps 1
  --save_strategy no
  --report_to none
  --add_version false
  --output_dir "$OUT/run"
)

echo "== 段 A：vLLM rollout（colocate，先验） =="
if .venv-swift/bin/swift rlhf "${COMMON_ARGS[@]}" \
     --use_vllm true --vllm_mode colocate \
     --vllm_gpu_memory_utilization 0.25 \
     2>&1 | tee "$OUT/console-vllm.log"; then
  echo "VLLM_ROLLOUT=ok" >> "$OUT/verdict.txt"
else
  echo "== 段 A 失败，回落 transformers rollout（留痕） =="
  cp "$OUT/console-vllm.log" "$OUT/console-vllm-failed.log" 2>/dev/null || true
  .venv-swift/bin/swift rlhf "${COMMON_ARGS[@]}" \
    2>&1 | tee "$OUT/console-transformers.log" \
    && echo "TRANSFORMERS_ROLLOUT=ok" >> "$OUT/verdict.txt" \
    || echo "SMOKE_FAILED" >> "$OUT/verdict.txt"
fi

kill $SAMPLER 2>/dev/null || true
sleep 1
echo "== 峰值显存 =="
sort -n "$GPU_CSV" | tail -1 | awk '{print $1" MiB (peak)"}'
echo "== orm-metrics =="
cat data/m5-grpo/orm-metrics.jsonl 2>/dev/null | tail -3
echo "== verdict =="
cat "$OUT/verdict.txt"

#!/usr/bin/env bash
# M4.5 冒烟：Qwen3-4B-Instruct-2507 LoRA（bf16，不量化）×10 步——管线验证非训练
#
# 配置要点：本冒烟不 QLoRA（16GB 放得下 4B bf16 LoRA）；
# max_steps 10 只验 管线/显存/checkpoint 落盘。
# 全量训练（epochs/lr 照标准配方起手）另跑，勿用本脚本结论外推训练效果。
# 前置：scripts/check_sft_template.py 对拍绿；m45-corpus/sft/train.jsonl 已生成。
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:?set MODEL to a local Qwen3-4B path}"

echo "== GPU 预检 =="
nvidia-smi --query-gpu=memory.free --format=csv,noheader

mkdir -p output/m45-smoke
LOG=output/m45-smoke/console.log

.venv-swift/bin/swift sft \
  --model "$MODEL" \
  --dataset m45-corpus/sft/train.jsonl \
  --template qwen3_nothinking \
  --tuner_type lora \
  --tuner_backend peft \
  --lora_rank 16 \
  --lora_alpha 32 \
  --lora_dropout 0 \
  --target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
  --torch_dtype bfloat16 \
  --max_steps 10 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --learning_rate 2e-4 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --max_length 8192 \
  --bf16 true \
  --gradient_checkpointing true \
  --packing false \
  --loss_scale default \
  --logging_steps 1 \
  --save_strategy steps \
  --save_steps 10 \
  --save_only_model true \
  --seed 20261006 \
  --data_seed 20261006 \
  --report_to none \
  --add_version false \
  --output_dir output/m45-smoke/run-lora10 \
  2>&1 | tee "$LOG"

echo "== 峰值显存 =="
nvidia-smi --query-gpu=memory.used --format=csv,noheader || true
echo "== checkpoint =="
ls -d output/m45-smoke/run-lora10/checkpoint-* 2>/dev/null || echo "MISSING CHECKPOINT"

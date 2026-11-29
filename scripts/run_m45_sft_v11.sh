#!/usr/bin/env bash
# M4.5 SFT v1.1:轨迹源并入(133=88+45)——C1' 基线列来源。
#
# 执行依据:预注册方案，见 docs/training-log.md。与 run_m45_sft_v1.sh
# 的差异仅两项(单变量纪律,与 v1 唯一差异=数据集):
#   --dataset m45-corpus/sft/train-v11.jsonl(替 train.jsonl)
#   --output_dir output/m45-sft-v11/run-lora-e5
# 其余超参一字不动(bs1×accum16+liger+5epoch+seed 20261006,承 v1 §3
# 两次 OOM 留痕后的修正口径)。步数 ⌈133/16⌉×5 ≈ 45 步,分钟级;
# 峰值显存沿用 v1 读数 10.89GiB(轨迹 deck 较短,无新风险)。
# 择优规则不变:heldout 10 例三格式指标(select_best_epoch.py),不按
# train loss。heldout 沿用教程 10 例格式监控集(轨迹源不切 heldout)。
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:?set MODEL to a local Qwen3-4B path}"

echo "== GPU 预检 =="
nvidia-smi --query-gpu=memory.free --format=csv,noheader

mkdir -p output/m45-sft-v11
LOG=output/m45-sft-v11/console.log

.venv-swift/bin/swift sft \
  --model "$MODEL" \
  --dataset m45-corpus/sft/train-v11.jsonl \
  --template qwen3_nothinking \
  --tuner_type lora \
  --tuner_backend peft \
  --lora_rank 16 \
  --lora_alpha 32 \
  --lora_dropout 0 \
  --target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
  --torch_dtype bfloat16 \
  --num_train_epochs 5 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 2e-4 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --max_length 8192 \
  --bf16 true \
  --gradient_checkpointing true \
  --packing false \
  --use_liger_kernel true \
  --loss_scale default \
  --logging_steps 1 \
  --save_strategy epoch \
  --save_steps 1 \
  --save_only_model true \
  --seed 20261006 \
  --data_seed 20261006 \
  --report_to none \
  --add_version false \
  --output_dir output/m45-sft-v11/run-lora-e5 \
  2>&1 | tee "$LOG"

echo "== 峰值显存 =="
nvidia-smi --query-gpu=memory.used --format=csv,noheader || true
echo "== checkpoints =="
ls -d output/m45-sft-v11/run-lora-e5/checkpoint-* 2>/dev/null || echo "MISSING CHECKPOINT"

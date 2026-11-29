#!/usr/bin/env bash
# M4.5 全量 SFT v1:Qwen3-4B-Instruct-2507 LoRA ×5 epoch——C1 基线列来源。
#
# 执行依据:预注册方案，见 docs/training-log.md。与 run_m45_smoke.sh 的
# 差异仅 spec 列出的四项;其余超参一字不差(单变量纪律):
#   epochs 5(替 max_steps 10)/ 有效 batch 16 / 逐 epoch 存档 /
#   output_dir output/m45-sft-v1/run-lora-e5
# 留痕(2026-10-06):spec 预注册 bs2×accum8 首跑 OOM(差 2.34GiB;冒烟验的
# 是 bs1 峰值 11.1GiB,bs2 激活近翻倍超 16GB)。改 bs1×accum16——有效
# batch 16 不变,仅 micro-batch 粒度;spec §3 已同步留痕。
# 留痕2(同日):bs1 仍 OOM 于 CE loss(8K 序列 float32 logits ~5GiB;冒烟
# 峰值系短样本运气,全量必碰长样本,p90=2865/max=5747)。加
# --use_liger_kernel true(fused CE 不实体化 logits,数学等价纯显存工程),
# max_length 8192 注册值零截断保留。liger-kernel 0.8.4(清华镜像)。
# 择优规则见 spec §3:heldout 10 例三格式指标,不按 train loss。
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:?set MODEL to a local Qwen3-4B path}"

echo "== GPU 预检 =="
nvidia-smi --query-gpu=memory.free --format=csv,noheader

mkdir -p output/m45-sft-v1
LOG=output/m45-sft-v1/console.log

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
  --output_dir output/m45-sft-v1/run-lora-e5 \
  2>&1 | tee "$LOG"

echo "== 峰值显存 =="
nvidia-smi --query-gpu=memory.used --format=csv,noheader || true
echo "== checkpoints =="
ls -d output/m45-sft-v1/run-lora-e5/checkpoint-* 2>/dev/null || echo "MISSING CHECKPOINT"

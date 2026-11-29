#!/usr/bin/env bash
# M4.5 SFT v1.2 阶段二:Qwen3-8B QLoRA(容量升档)——C1'' 基线列来源。
#
# 执行依据:预注册方案，见 docs/training-log.md。与 run_m45_sft_v11.sh
# 的差异仅 spec 列出的三处(单变量纪律):
#   --model Qwen3-8B(替 4B;spec"7B"查无此仓的事实性修正)+ 
#   --template qwen3(替 qwen3_nothinking;8B 官方非思考语义=空 think
#     块前缀,对拍 2026-10-07 绿/qwen3_nothinking 红)
#   QLoRA 量化参数(swift 4.5 口径:quant_method=bnb + quant_bits=4,
#     首跑两修正留痕:枚举非 bnb4bit、需显式 quant_bits;nf4/double
#     系默认值仍显式声明;bnb 0.50.2)
#   --output_dir output/m45-sft-v12/run-qlora-e5
# 数据(train-v11.jsonl 133)与其余超参一字不动(bs1×accum16+liger+
# 5epoch+seed 20261006)。步数同 45。显存留痕:8B 4bit 权重≈5.5G,
# 激活@hidden 4096 上探;若 OOM 先降 max_length 8192→6144(spec §2
# 预注册的处置路径),不动 bs。
# 择优:heldout 10 例三格式(select_best_epoch,8B 同 heldout)。
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:?set MODEL to a local Qwen3-8B path}"

echo "== GPU 预检 =="
nvidia-smi --query-gpu=memory.free --format=csv,noheader

mkdir -p output/m45-sft-v12
LOG=output/m45-sft-v12/console.log

.venv-swift/bin/swift sft \
  --model "$MODEL" \
  --dataset m45-corpus/sft/train-v11.jsonl \
  --template qwen3 \
  --tuner_type lora \
  --tuner_backend peft \
  --quant_method bnb \
  --quant_bits 4 \
  --bnb_4bit_compute_dtype bfloat16 \
  --bnb_4bit_quant_type nf4 \
  --bnb_4bit_use_double_quant true \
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
  --output_dir output/m45-sft-v12/run-qlora-e5 \
  2>&1 | tee "$LOG"

echo "== 峰值显存 =="
nvidia-smi --query-gpu=memory.used --format=csv,noheader || true
echo "== checkpoints =="
ls -d output/m45-sft-v12/run-qlora-e5/checkpoint-* 2>/dev/null || echo "MISSING CHECKPOINT"

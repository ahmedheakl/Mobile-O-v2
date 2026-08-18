#!/bin/bash
# Stage-1 pretraining (cross-modal alignment) with the MiniCPM-V-4.6 backbone.
#
# Same recipe as scripts/Mobile-O-0.5B/pre_train.sh -- identical optimiser, schedule,
# batch size, epochs, save policy and sequence length. Only what MiniCPM actually
# requires is different:
#
#   * mobileo/train/train_minicpm.py, checkpoints/MiniCPM-V-4.6, --version qwen3
#   * --vlm_num_layers 1 (matches sft_minicpm_512px*.sh, so the pretrained connector
#     loads into SFT without a shape mismatch)
#   * zero1_pretrain.json, not zero3.json. pre_train.sh ran --nproc_per_node=1, where
#     ZeRO-3 shards nothing. Across 8 ranks ZeRO-3 partitions the parameters, and the
#     in-loop sampling/benchmark code reads dit/connector/vae weights directly rather
#     than through the DeepSpeed engine, so it would see empty shards. ZeRO-1 shards
#     only optimiser state and is what the working MiniCPM SFT runs use.
#   * --min_lr 2e-6 replaces --lr_scheduler_kwargs '{"min_lr": 2e-6}'. That flag cannot
#     be passed (the local TrainingArguments declares it as a plain `dict`, so argparse
#     calls dict("{...}") on the string) and was inert anyway: train_minicpm.py pops
#     "min_lr" out of it and derives min_lr_rate from --min_lr. pre_train.sh also had a
#     missing "\" on that line, which silently dropped every flag after it.
#   * --dataloader_num_workers 24, not 8. At 8 every 8th step stalled 44 s against a
#     9 s median with all workers pinned at 100% CPU: decoding the 725 KB JourneyDB
#     JPEGs is CPU-bound and the box has 512 cores. Worker count does not change the
#     batch order (that is seed-driven), only prefetch depth.
#
# All GPUs train. GenEval and DPG-Bench run *inside* the training loop every
# --benchmark_every_steps steps: each rank generates its shard of the prompt set from
# the weights already in memory, then rank 0 drives the two official scorers across all
# GPUs. No watcher process, no spare GPU, no checkpoint reload.
#
#   usage: bash scripts/Mobile-O-0.5B/pre_train_minicpm.sh [RUN_NAME]
#   env:   MAX_STEPS   (default -1 -> use --num_train_epochs, as pre_train.sh does)
#          BENCH_EVERY (default 5000 -> benchmark cadence, matches --save_steps)
#          NPROC/GPUS  (default all 8)
set -euo pipefail
cd /data/fast0/users/ahmed_heakl/Mobile-O

# Caches and the DPG scorer env live OUTSIDE the repo on purpose: the HF Arrow cache
# alone reaches ~130 GB and the conda env ~6 GB, and neither belongs anywhere near a
# commit. Override CACHE_ROOT/DPG_PYTHON if you keep them elsewhere.
CACHE_ROOT=${CACHE_ROOT:-/data/fast0/users/ahmed_heakl/mobileo_cache}
DPG_PYTHON=${DPG_PYTHON:-/data/fast0/users/ahmed_heakl/conda_envs/dpg/bin/python}
GENEVAL_PYTHON=${GENEVAL_PYTHON:-/data/fast4/conda/envs/geneval/bin/python}

export HF_DATASETS_CACHE=$CACHE_ROOT/hf_datasets
export WANDB_DIR=$CACHE_ROOT/wandb
export WANDB_CACHE_DIR=$CACHE_ROOT/wandb
export MODELSCOPE_CACHE=$CACHE_ROOT/modelscope
export WANDB_MODE=online
mkdir -p "$WANDB_DIR" "$HF_DATASETS_CACHE" "$MODELSCOPE_CACHE" logs

RUN_NAME=${1:-Mobile-O-0.5B-Pretrain-minicpm}
OUTPUT_FOLDER=checkpoints
OUT=$OUTPUT_FOLDER/$RUN_NAME
SEED=42
MAX_STEPS=${MAX_STEPS:--1}
BENCH_EVERY=${BENCH_EVERY:-5000}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
NPROC=${NPROC:-8}
PY=/data/fast4/conda/envs/mobileov2/bin

test -d "$OUTPUT_FOLDER/MiniCPM-V-4.6" || { echo "missing $OUTPUT_FOLDER/MiniCPM-V-4.6"; exit 1; }
test -x "$GENEVAL_PYTHON" || { echo "missing GenEval interpreter $GENEVAL_PYTHON"; exit 1; }
test -x "$DPG_PYTHON"     || { echo "missing DPG interpreter $DPG_PYTHON"; exit 1; }

mkdir -p "$OUT"
# every run records what produced it, in its own folder
cat > "$OUT/run_meta.json" <<EOF
{
  "run_name": "$RUN_NAME",
  "git_commit": "$(git rev-parse HEAD)",
  "git_dirty": $(test -n "$(git status --porcelain)" && echo true || echo false),
  "seed": $SEED,
  "max_steps": $MAX_STEPS,
  "benchmark_every_steps": $BENCH_EVERY,
  "gpus": "$GPUS",
  "started": "$(date -Is)"
}
EOF

PORT=$($PY/python - <<'PY'
import socket as s
sock = s.socket(); sock.bind(('', 0))
print(sock.getsockname()[1]); sock.close()
PY
)

CUDA_VISIBLE_DEVICES=$GPUS MASTER_ADDR=127.0.0.1 MASTER_PORT=$PORT \
$PY/torchrun --nnodes=1 --nproc_per_node=$NPROC --master_port $PORT \
    mobileo/train/train_minicpm.py \
    --deepspeed ./deepspeed_scripts/zero1_pretrain.json \
    --diffusion_name_or_path Efficient-Large-Model/Sana_600M_512px_diffusers \
    --vlm_num_layers 1 \
    --is_train True \
    --model_name_or_path $OUTPUT_FOLDER/MiniCPM-V-4.6 \
    --version qwen3 \
    --data_type mix \
    --image_folder data/Mobile-O-Pre-Train \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --freeze_backbone True \
    --fp16 False \
    --bf16 True \
    --seed $SEED \
    --output_dir $OUT \
    --aspect_ratio_size 512 512 \
    --num_train_epochs 5 \
    --max_steps $MAX_STEPS \
    --per_device_train_batch_size 64 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --eval_strategy no \
    --save_strategy steps \
    --save_steps 5000 \
    --save_total_limit 3 \
    --learning_rate 2e-4 \
    --weight_decay 0.01 \
    --warmup_ratio 0.02 \
    --lr_scheduler_type cosine_with_min_lr \
    --min_lr 2e-6 \
    --max_grad_norm 0.5 \
    --adam_beta2 0.95 \
    --model_max_length 512 \
    --logging_steps 10 \
    --sample_every_steps $BENCH_EVERY \
    --benchmark_every_steps $BENCH_EVERY \
    --benchmark_geneval True \
    --benchmark_dpg True \
    --geneval_python $GENEVAL_PYTHON \
    --dpg_python $DPG_PYTHON \
    --ddp_timeout 14400 \
    --tf32 True \
    --gradient_checkpointing True \
    --dataloader_num_workers 24 \
    --lazy_preprocess True \
    --report_to wandb \
    --run_name $RUN_NAME 2>&1 | tee logs/$RUN_NAME.txt

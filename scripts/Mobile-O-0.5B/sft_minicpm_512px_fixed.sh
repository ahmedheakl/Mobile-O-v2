export HF_DATASETS_CACHE="/data/fast0/users/ahmed_heakl/.cache/huggingface/datasets"
export WANDB_DIR="/data/fast0/users/ahmed_heakl/.cache/wandb"
export WANDB_CACHE_DIR="/data/fast0/users/ahmed_heakl/.cache/wandb"
export WANDB_MODE=online
mkdir -p $WANDB_DIR
mkdir -p $HF_DATASETS_CACHE
suffix=${1:-"fixed"}
RUN_NAME=Mobile-O-0.5B-SFT-minicpm-512px-${suffix}
OUTPUT_FOLDER=checkpoints
PORT=$(python - <<'PY'
import socket as s
sock=s.socket(); sock.bind(('',0))
print(sock.getsockname()[1]); sock.close()
PY
)
# First 5 GPUs.
CUDA_VISIBLE_DEVICES=0,1,3 \
MASTER_ADDR=127.0.0.1 MASTER_PORT=$PORT \
torchrun --nnodes=1 --nproc_per_node=3 --master_port $PORT \
    mobileo/train/train_minicpm.py \
    --deepspeed ./deepspeed_scripts/zero1.json \
    --diffusion_name_or_path Efficient-Large-Model/Sana_600M_512px_diffusers \
    --vlm_num_layers 1 \
    --model_name_or_path checkpoints/MiniCPM-V-4.6 \
    --version qwen3 \
    --data_type mix \
    --image_folder data/Mobile-O-SFT \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --freeze_backbone True \
    --fp16 False \
    --bf16 True \
    --is_train True \
    --output_dir $OUTPUT_FOLDER/$RUN_NAME \
    --aspect_ratio_size 512 512 \
    --num_train_epochs 20 \
    --per_device_train_batch_size 32 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 1 \
    --eval_strategy no \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 3 \
    --learning_rate 2e-4 \
    --weight_decay 0.01 \
    --warmup_ratio 0.05 \
    --lr_scheduler_type cosine_with_min_lr \
    --adam_beta2 0.95 \
    --model_max_length 512 \
    --logging_steps 10 \
    --sample_every_steps 500 \
    --fid_jsonl /data/fast4/hf_cache/mobileo_fid30/fid_v17.jsonl \
    --tf32 True \
    --gradient_checkpointing True \
    --dataloader_num_workers 8 \
    --lazy_preprocess True \
    --report_to wandb \
    --run_name $RUN_NAME 2>&1 | tee logs/$RUN_NAME.txt

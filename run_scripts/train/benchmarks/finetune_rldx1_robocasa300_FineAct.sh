#!/bin/bash
#SBATCH --job-name=finetune_RLDX-1_combined_robocasa_kitchen_300_FineAct_eccv_rebuttal
#SBATCH --nodes=1
#SBATCH --gpus=8
#SBATCH --partition=h100
#SBATCH --output=out/%j-finetune_RLDX-1_combined_robocasa_kitchen_300_FineAct_eccv_rebuttal.out
#SBATCH --error=out/%j-finetune_RLDX-1_combined_robocasa_kitchen_300_FineAct_eccv_rebuttal.err
#SBATCH --comment "finetune_RLDX-1_combined_robocasa_kitchen_300_FineAct_eccv_rebuttal"
export WANDB_PROJECT=RLDX-finetune-FineAct
export WANDB_API_KEY=66a73856614bc24a07523f3fbee42482fcbeffe3
export HF_TOKEN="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"
export NO_ALBUMENTATIONS_UPDATE=1

set -euo pipefail


# ── Recipe ─────────────────────────────────────────────
BASE_MODEL_PATH="/sjw_alinlab1/home/jungwook/RLDX-1/ckpt/RLDX-1-PT"
CKPT_NAME="rldx1_ft_robocasa300_bsz1024_FineAct_sd05"
RUN_NAME_S1="${CKPT_NAME}_stage1"
RUN_NAME_S2="${CKPT_NAME}_stage2"
# ───────────────────────────────────────────────────────

NUM_GPUS=8
BASE_DIR=/sjw_alinlab1/home/jungwook/RLDX-1
DATA_DIR="/storage1/sjw_dataset/dataset/huggingface/lerobot/shared/robocasa_preprocessed/robocasa_mg_gr00t_300"

CKPT_DIR_S1="$BASE_DIR/ckpt/rldx1/finetuned-FineAct/robocasa/${CKPT_NAME}_stage1"
CKPT_DIR_S2="$BASE_DIR/ckpt/rldx1/finetuned-FineAct/robocasa/${CKPT_NAME}_stage2"
MODALITY_CONFIG_PATH="$BASE_DIR/rldx/configs/data/robocasa_config.py"
COLOR_JITTER_PARAMS="brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08"

# RoboCasa action layout (after modality_keys re-concat in robocasa_config.py):
#   0..2  end_effector_position  (continuous, delta)
#   3..5  end_effector_rotation  (continuous, delta, axis_angle)
#   6     gripper_close          (NATIVE DISCRETE, int [0,1])
#   7..10 base_motion            (continuous, delta)
#   11    control_mode           (NATIVE DISCRETE, int [0,1])
# Total action dim used by CTF heads = 12, native-discrete dims = {6, 11}.



cd "$BASE_DIR"

# ── Stage 1: Action-Aware Pretraining ──────────────────────────────────
# Train QFormer (taking the last frozen-layer hidden state as input) plus
# Coarse-to-Fine discrete heads alongside the action model.
# The VLM is truncated to the layer just below tune_top_llm_layers and is
# fully frozen — QFormer replaces the originally-trainable top layers.
export MASTER_PORT=$(shuf -i 20000-30000 -n 1)
uv run torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT \
    rldx/experiment/launch_train_FineAct.py \
        --training-stage stage1 \
        --n-cog-tokens 64 \
        --num-qformer-queries 64 \
        --qformer-num-layers 4 \
        --qformer-num-heads 8 \
        --qformer-dropout 0.0 \
        --qformer-mlp-ratio 4.0 \
        --ctf-num-levels 3 \
        --ctf-num-bins 8 \
        --ctf-action-dim 12 \
        --ctf-discrete-action-indices 6 11 \
        --ctf-head-hidden-ratio 4.0 \
        --fineact-action-loss-weight 1.0 \
        --fineact-ctf-loss-weight 1.0 \
        --video-length 4 \
        --dataset-path "$DATA_DIR" \
        --dataloader-num-workers 12 \
        --embodiment-tag GENERAL_EMBODIMENT \
        --modality-config-path "$MODALITY_CONFIG_PATH" \
        --color-jitter-params $COLOR_JITTER_PARAMS \
        --state-dropout-prob 0.5 \
        --base-model-path "$BASE_MODEL_PATH" \
        --output-dir "$CKPT_DIR_S1" \
        --num-gpus $NUM_GPUS \
        --save-total-limit 3 \
        --save-steps 5000 \
        --max-steps 60000 \
        --global-batch-size 64 \
        --use-wandb \
        --wandb-project "$WANDB_PROJECT" \
        --experiment-name "$RUN_NAME_S1"

# ── Stage 2: Policy Fine-Tuning with Frozen QFormer Alignment ──────────
# Load fresh PT VLA + Stage-1 QFormer (frozen). Append 64 learnable tokens
# to the SA stream and align them with the QFormer output at MSAT block 9
# (3/4 of 12 = 4 double + 8 single).
QFORMER_CKPT_PATH=$(ls -d "$CKPT_DIR_S1"/checkpoint-* 2>/dev/null | sort -V | tail -n 1)
if [[ -z "$QFORMER_CKPT_PATH" ]]; then
    echo "[FineAct] No Stage 1 checkpoint found under $CKPT_DIR_S1" >&2
    exit 1
fi
echo "[FineAct] Using Stage 1 QFormer ckpt: $QFORMER_CKPT_PATH"

export MASTER_PORT=$(shuf -i 20000-30000 -n 1)
uv run torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT \
    rldx/experiment/launch_train_FineAct.py \
        --training-stage stage2 \
        --qformer-ckpt-path "$QFORMER_CKPT_PATH" \
        --n-cog-tokens 64 \
        --num-qformer-queries 64 \
        --qformer-num-layers 4 \
        --qformer-num-heads 8 \
        --qformer-dropout 0.0 \
        --qformer-mlp-ratio 4.0 \
        --qformer-align-block-idx 9 \
        --qformer-loss-lambda 0.2 \
        --video-length 4 \
        --dataset-path "$DATA_DIR" \
        --dataloader-num-workers 12 \
        --embodiment-tag GENERAL_EMBODIMENT \
        --modality-config-path "$MODALITY_CONFIG_PATH" \
        --color-jitter-params $COLOR_JITTER_PARAMS \
        --state-dropout-prob 0.5 \
        --base-model-path "$BASE_MODEL_PATH" \
        --output-dir "$CKPT_DIR_S2" \
        --num-gpus $NUM_GPUS \
        --save-total-limit 3 \
        --save-steps 5000 \
        --max-steps 60000 \
        --global-batch-size 256 \
        --use-wandb \
        --wandb-project "$WANDB_PROJECT" \
        --experiment-name "$RUN_NAME_S2"

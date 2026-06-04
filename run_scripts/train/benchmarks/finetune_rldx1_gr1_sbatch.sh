#!/bin/sh
#SBATCH --job-name=rldx1_ft_gr1_tabletop_1000demo_baseline
#SBATCH --partition=gpu
#SBATCH --gres=gpu:b200:4
#SBATCH --nodes=1
#SBATCH --nodelist=DCTN-0508124938-3
#SBATCH --time=03:00:00
#SBATCH --output=/NHNHOME/data/wook/RLDX-1/slurm/logs/rldx1_ft_gr1_tabletop_1000demo_baseline_%j.out
#SBATCH --error=/NHNHOME/data/wook/RLDX-1/slurm/logs/rldx1_ft_gr1_tabletop_1000demo_baseline_%j.err

set -euo pipefail

export WANDB_PROJECT=RLDX-finetune-FineAct
export WANDB_API_KEY=66a73856614bc24a07523f3fbee42482fcbeffe3
export HF_TOKEN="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"
export NO_ALBUMENTATIONS_UPDATE=1

# ── Recipe ─────────────────────────────────────────────
BASE_MODEL_PATH="/NHNHOME/data/wook/RLDX-1/ckpt/RLDX-1-PT"
CKPT_NAME="rldx1_ft_gr1_tabletop_1000demo_baseline"
RUN_NAME="$CKPT_NAME"
# ───────────────────────────────────────────────────────

NUM_GPUS=4
BASE_DIR="/NHNHOME/data/wook/RLDX-1"
DATA_ROOT="/NHNHOME/data/wook/dataset/gr00t_unified"
DATA_MIX="gr1_tabletop_1000demo"

CKPT_DIR="$BASE_DIR/ckpt/rldx1/finetuned/gr1_tabletop/$CKPT_NAME"
MODALITY_CONFIG_PATH="$BASE_DIR/rldx/configs/data/gr1_config.py"
COLOR_JITTER_PARAMS="brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08"

cd "$BASE_DIR"
export MASTER_PORT=$(shuf -i 20000-30000 -n 1)
# NHNHOME B200: training runs on the pixi-managed ``rldx`` env (sm_100).
# See docs/b200_setup.md for why this is not ``uv run``.
pixi run -e rldx torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT \
    rldx/experiment/launch_train.py \
        --n-cog-tokens 64 \
        --video-length 4 \
        --pt-dataset-root "$DATA_ROOT" \
        --pt-dataset-mix "$DATA_MIX" \
        --dataloader-num-workers 8 \
        --embodiment-tag GENERAL_EMBODIMENT \
        --modality-config-path "$MODALITY_CONFIG_PATH" \
        --color-jitter-params $COLOR_JITTER_PARAMS \
        --state-dropout-prob 0.5 \
        --base-model-path "$BASE_MODEL_PATH" \
        --output-dir "$CKPT_DIR" \
        --num-gpus $NUM_GPUS \
        --save-total-limit 10 \
        --save-steps 1000 \
        --max-steps 60000 \
        --global-batch-size 1024 \
        --use-wandb \
        --wandb-project "$WANDB_PROJECT" \
        --experiment-name "$RUN_NAME"

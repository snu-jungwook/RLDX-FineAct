#!/bin/sh
#SBATCH --job-name=rldx1_ft_gr1_tabletop_1000demo_FineAct_scale_up
#SBATCH --partition=gpu
#SBATCH --gres=gpu:b200:8
#SBATCH --nodes=1
#SBATCH --nodelist=DCTN-0508124938-3
#SBATCH --time=72:00:00
#SBATCH --output=/NHNHOME/data/wook/RLDX-1/slurm/logs/rldx1_ft_gr1_tabletop_1000demo_FineAct_scale_up_%j.out
#SBATCH --error=/NHNHOME/data/wook/RLDX-1/slurm/logs/rldx1_ft_gr1_tabletop_1000demo_FineAct_scale_up_%j.err

set -euo pipefail

export WANDB_PROJECT=RLDX-finetune-FineAct
export WANDB_API_KEY=66a73856614bc24a07523f3fbee42482fcbeffe3
export HF_TOKEN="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"
export NO_ALBUMENTATIONS_UPDATE=1

# ── Recipe ─────────────────────────────────────────────
BASE_MODEL_PATH="/NHNHOME/data/wook/RLDX-1/ckpt/RLDX-1-PT"
CKPT_NAME="rldx1_ft_gr1_tabletop_1000demo_FineAct_scale_up"
RUN_NAME_S1="${CKPT_NAME}_stage1"
RUN_NAME_S2="${CKPT_NAME}_stage2"
# ───────────────────────────────────────────────────────

NUM_GPUS=8
BASE_DIR="/NHNHOME/data/wook/RLDX-1"
DATA_ROOT="/NHNHOME/data/wook/dataset/g0_pretrained"

# Stage 1: FineAct g0_pretrain_v1 mixture (OXE 26 + humanoid×2 + action_net +
# gr1_unified.*×24). modality_config 는 pt_data_config.py 가 OXE/humanoid/
# action_net 을 등록하고, chain-import 된 gr1_config.py 가 GENERAL_EMBODIMENT
# (gr1_unified.*) 까지 같이 등록.
DATA_MIX_S1="g0_pretrain_v1"
MODALITY_CONFIG_PATH_S1="$BASE_DIR/rldx/configs/data/pt_data_config.py"

# Stage 2: 기존대로 gr1 1000-demo 단일 임베디먼트 fine-tune.
DATA_MIX_S2="gr1_tabletop_1000demo"
MODALITY_CONFIG_PATH_S2="$BASE_DIR/rldx/configs/data/gr1_config.py"

CKPT_DIR_S1="$BASE_DIR/ckpt/rldx1/finetuned-FineAct/gr1_tabletop_scale_up/${CKPT_NAME}_stage1"
CKPT_DIR_S2="$BASE_DIR/ckpt/rldx1/finetuned-FineAct/gr1_tabletop_scale_up/${CKPT_NAME}_stage2"
COLOR_JITTER_PARAMS="brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08"




cd $BASE_DIR



# ── Stage 1: Action-Aware Pretraining ──────────────────────────────────
# Train QFormer (taking the last frozen-layer hidden state as input) plus
# Coarse-to-Fine discrete heads alongside the action model.
# The VLM is truncated to the layer just below tune_top_llm_layers and is
# fully frozen — QFormer replaces the originally-trainable top layers.
#export MASTER_PORT=$(shuf -i 20000-30000 -n 1)
# NHNHOME B200: training runs on the pixi-managed ``rldx`` env (sm_100).
# See docs/b200_setup.md for why this is not ``uv run``.
#pixi run -e rldx torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT \
#    rldx/experiment/launch_train_FineAct.py \
#        --training-stage stage1 \
#        --n-cog-tokens 64 \
#        --num-qformer-queries 64 \
#        --qformer-num-layers 4 \
#        --qformer-num-heads 8 \
#        --qformer-dropout 0.0 \
#        --qformer-mlp-ratio 4.0 \
#        --ctf-num-levels 3 \
#        --ctf-num-bins 8 \
#        --ctf-action-dim 29 \
#        --ctf-head-hidden-ratio 4.0 \
#        --per-embodiment-discrete-specs \
#        --merge-eef-discrete-heads \
#        --ctf-force-all-continuous \
#        --zero-touch-unused-discrete-heads \
#        --fineact-action-loss-weight 1.0 \
#        --fineact-ctf-loss-weight 1.0 \
#        --video-length 4 \
#        --pt-dataset-root "$DATA_ROOT" \
#        --pt-dataset-mix "$DATA_MIX_S1" \
#        --dataloader-num-workers 8 \
#        --embodiment-tag GENERAL_EMBODIMENT \
#        --modality-config-path "$MODALITY_CONFIG_PATH_S1" \
#        --color-jitter-params $COLOR_JITTER_PARAMS \
#        --state-dropout-prob 0.5 \
#        --base-model-path "$BASE_MODEL_PATH" \
#        --output-dir "$CKPT_DIR_S1" \
#        --num-gpus $NUM_GPUS \
#        --save-total-limit 5 \
#        --save-steps 10000 \
#        --max-steps 100000 \
#        --global-batch-size 256 \
#        --learning-rate 1e-5 \
#        --use-wandb \
#        --wandb-project "$WANDB_PROJECT" \
#        --experiment-name "$RUN_NAME_S1"
        #--tune-llm \
        #--optim adamw_torch \

# ── Stage 2: Policy Fine-Tuning with Frozen QFormer Alignment ──────────
# Load fresh PT VLA + Stage-1 QFormer (frozen). Append 64 learnable tokens
# to the SA stream and align them with the QFormer output at MSAT block 9
# (3/4 of 12 = 4 double + 8 single).
QFORMER_CKPT_PATH=$(ls -d "$CKPT_DIR_S1"/${CKPT_NAME}_stage1/checkpoint-* 2>/dev/null | sort -V | tail -n 1)
if [[ -z "$QFORMER_CKPT_PATH" ]]; then
    echo "[FineAct] No Stage 1 checkpoint found under $CKPT_DIR_S1" >&2
    exit 1
fi
echo "[FineAct] Using Stage 1 QFormer ckpt: $QFORMER_CKPT_PATH"

export MASTER_PORT=$(shuf -i 20000-30000 -n 1)
# NHNHOME B200: same pixi rldx env as stage1.
pixi run -e rldx torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT \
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
        --pt-dataset-root "/NHNHOME/data/wook/dataset/gr00t_unified" \
        --pt-dataset-mix "gr1_tabletop_1000demo" \
        --dataloader-num-workers 8 \
        --embodiment-tag GENERAL_EMBODIMENT \
        --modality-config-path "$MODALITY_CONFIG_PATH_S2" \
        --color-jitter-params $COLOR_JITTER_PARAMS \
        --state-dropout-prob 0.5 \
        --base-model-path "$BASE_MODEL_PATH" \
        --output-dir "$CKPT_DIR_S2" \
        --num-gpus $NUM_GPUS \
        --save-total-limit 5 \
        --save-steps 1000 \
        --max-steps 60000 \
        --global-batch-size 1024 \
        --use-wandb \
        --wandb-project "$WANDB_PROJECT" \
        --experiment-name "$RUN_NAME_S2"

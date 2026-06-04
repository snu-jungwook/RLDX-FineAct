#!/usr/bin/env bash
#SBATCH --job-name="Eval_RLDX-1-gr1-pt_gr1_tabletop_reproduce_eccv_rebuttal"
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --comment="Eval_RLDX-1-gr1-pt_gr1_tabletop_reproduce_eccv_rebuttal"
#SBATCH --partition=background
#SBATCH --array=0-23
#SBATCH --output=out/%j_%x_%A_%a.out
#SBATCH --error=out/%j_%x_%A_%a.err

set -euo pipefail
export NO_ALBUMENTATIONS_UPDATE=1

MODEL_PATH="/sjw_alinlab1/home/jungwook/RLDX-1/ckpt/RLDX-1-FT-GR1"
BASE_DIR="/sjw_alinlab1/home/jungwook/RLDX-1"
GR1_PY="$BASE_DIR/rldx/eval/sim/robocasa-gr1-tabletop-tasks/robocasa_uv/.venv/bin/python"
SLURM_ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
PORT_BASE="${PORT_BASE:-20100}"
PORT=$(( PORT_BASE + (SLURM_ARRAY_TASK_ID * 100) + (RANDOM % 100) ))
N_EPISODES="${N_EPISODES:-50}"

TASKS=(
  "PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_Env"
  "PnPPotatoToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env"
  "PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env"
  "PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_Env"
  "PnPWineToCabinetClose_GR1ArmsAndWaistFourierHands_Env"
  "PnPCanToDrawerClose_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromCuttingboardToBasketSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromCuttingboardToPotSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromPlacematToBasketSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromPlacematToBowlSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromPlacematToPlateSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromPlacematToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromPlateToBowlSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromPlateToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromPlateToPanSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromPlateToPlateSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromTrayToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromTrayToPotSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromTrayToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_Env"
  "PosttrainPnPNovelFromTrayToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_Env"
)

TAG=$(echo "$MODEL_PATH" | tr '/' '_')
OUT_ROOT="$BASE_DIR/output_final/gr1_tabletop/$TAG"
mkdir -p "$OUT_ROOT"

echo "[i] Model path : $MODEL_PATH"
echo "[i] Tasks      : ${#TASKS[@]}"
echo "[i] Episodes   : $N_EPISODES per task"

cd "$BASE_DIR"
uv run python rldx/eval/run_rldx_server.py \
    --model-path "$MODEL_PATH" \
    --embodiment-tag GENERAL_EMBODIMENT \
    --use-sim-policy-wrapper \
    --host 127.0.0.1 --port "$PORT" &
SERVE_PID=$!
trap 'kill "$SERVE_PID" 2>/dev/null || true' EXIT

sleep 30

if [ -z "${TASKS[$SLURM_ARRAY_TASK_ID]:-}" ]; then
  echo "[!] Invalid SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID (valid: 0-$((${#TASKS[@]} - 1)))"
  exit 1
fi

task="${TASKS[$SLURM_ARRAY_TASK_ID]}"
out_dir="$OUT_ROOT/$task"
mkdir -p "$out_dir"
echo "[i] === $task (array task: $SLURM_ARRAY_TASK_ID) ==="
"$GR1_PY" "$BASE_DIR/rldx/eval/rollout_policy.py" \
    --policy_client_host 127.0.0.1 --policy_client_port "$PORT" \
    --env_name "gr1_unified/$task" \
    --n_episodes "$N_EPISODES" \
    --max_episode_steps 720 \
    --n_action_steps 16 \
    --n_envs 1 \
    --video_dir "$out_dir" 2>&1 | tee "$out_dir/eval.log"

echo "[i] All done. Outputs under $OUT_ROOT"

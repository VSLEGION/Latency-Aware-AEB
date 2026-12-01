#!/bin/bash
# detect.sbatch — run all 6 detection configs as a SLURM array (BUILD_SPEC Step 3).
# 3 models (yolo11n/s/m) x 2 precisions (fp32/fp16) = array indices 0..5.
#
# Adjust partition / account / module lines to match /data/cmpe249-fa26/README.
# GPU nodes have no internet: weights + data must already be on disk (setup_hpc.sh).
#
# Submit:  sbatch slurm/detect.sbatch
# Debug a single config first in an interactive session:
#   srun --gres=gpu:1 --pty bash
#   python -m src.detect --model yolo11n --prec fp32 --limit-frames 5 \
#       --data-root "$DATA_ROOT" --out results/detections
#
#SBATCH --job-name=ms2m_detect
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-5
#SBATCH --output=slurm/logs/detect_%A_%a.out
#SBATCH --error=slurm/logs/detect_%A_%a.err

set -euo pipefail
mkdir -p slurm/logs results/detections

MODELS=(yolo11n yolo11s yolo11m)
PRECS=(fp32 fp16)
IDX=${SLURM_ARRAY_TASK_ID:-0}
MODEL=${MODELS[$(( IDX / 2 ))]}
PREC=${PRECS[$(( IDX % 2 ))]}

# --- activate the env (edit to match the cluster) ---
# module load anaconda/2024 || true
source activate ms2m 2>/dev/null || conda activate ms2m

DATA_ROOT=${DATA_ROOT:-/data/cmpe249-fa26/kitti_tracking}

echo "[$(date)] config idx=$IDX  model=$MODEL  prec=$PREC  data=$DATA_ROOT"
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

srun python -m src.detect \
    --model "$MODEL" --prec "$PREC" \
    --config configs/exp.yaml \
    --data-root "$DATA_ROOT" \
    --out results/detections \
    --device 0

echo "[$(date)] done idx=$IDX"

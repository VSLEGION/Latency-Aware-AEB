#!/bin/bash
# latency.sbatch — H1 (HPC GPU) latency for all 6 configs (BUILD_SPEC Step 5).
# 3 models x 2 precisions = array 0..5. Hardware label auto-detected from the GPU.
#
# The CPU proxy (H3) does NOT need a GPU node — run it separately (see bottom).
# Adjust partition / account / module lines to /data/cmpe249-fa26/README.
#
# Submit:  sbatch slurm/latency.sbatch
#
#SBATCH --job-name=ms2m_latency
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-5
#SBATCH --output=slurm/logs/latency_%A_%a.out
#SBATCH --error=slurm/logs/latency_%A_%a.err

set -euo pipefail
mkdir -p slurm/logs results/latency_raw

MODELS=(yolo11n yolo11s yolo11m)
PRECS=(fp32 fp16)
IDX=${SLURM_ARRAY_TASK_ID:-0}
MODEL=${MODELS[$(( IDX / 2 ))]}
PREC=${PRECS[$(( IDX % 2 ))]}

source activate ms2m 2>/dev/null || conda activate ms2m
DATA_ROOT=${DATA_ROOT:-/data/cmpe249-fa26/kitti_tracking}

echo "[$(date)] H1 GPU latency  model=$MODEL prec=$PREC"
srun python -m src.latency \
    --model "$MODEL" --prec "$PREC" \
    --config configs/exp.yaml --data-root "$DATA_ROOT" \
    --device cuda:0 --warmup 50 --timed 500 \
    --out results/latency.csv --raw-dir results/latency_raw

# ---------------------------------------------------------------------------
# H3 CPU proxy (fp32 only, 4 threads) — run on a CPU node / login shell:
#   for M in yolo11n yolo11s yolo11m; do
#     python -m src.latency --model $M --prec fp32 \
#         --device cpu --cpu-threads 4 --warmup 50 --timed 500 \
#         --data-root "$DATA_ROOT"
#   done
# H4 Jetson (optional): add --hardware-name jetson_tx1 on the board.
# ---------------------------------------------------------------------------

#!/usr/bin/env bash
# setup_hpc.sh — one-time environment setup on the SJSU HPC head node.
# BUILD_SPEC Section 3. GPU nodes have NO internet: do all installs and
# downloads HERE on the head node, then run compute through SLURM.
#
# Read /data/cmpe249-fa26/README first. If it disagrees with this script,
# the README wins (module names, conda path, CUDA build, hostnames).
set -euo pipefail

ENV_NAME="ms2m"
PY_VERSION="3.11"

# 1. Load conda (adjust to the module the class README names).
# module load anaconda/2024 || module load miniconda || true

# 2. Create and activate the environment.
conda create -y -n "${ENV_NAME}" python="${PY_VERSION}"
# shellcheck disable=SC1091
source activate "${ENV_NAME}" || conda activate "${ENV_NAME}"

# 3. Install deps on the head node (internet available here, not on GPU nodes).
#    Pin the torch/torchvision CUDA build the cluster README specifies.
pip install --upgrade pip
pip install -r "$(dirname "$0")/requirements.txt"

# 4. Pre-download YOLO weights so GPU jobs never need the network.
#    (Ultralytics caches to ~/.config/Ultralytics and the CWD.)
python - <<'PY'
from ultralytics import YOLO
for name in ["yolo11n", "yolo11s", "yolo11m"]:
    try:
        YOLO(f"{name}.pt")
        print("fetched", name)
    except Exception as e:  # fall back to yolov8 if yolo11 unavailable
        print("skip", name, e)
PY

# 5. Sanity check: CUDA must be visible when run on a GPU node via srun/sbatch.
echo "Run this on a GPU node (srun ... python):"
echo "  python -c \"import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))\""
echo "Save the nvidia-smi GPU name for the latency hardware label (Step 5)."

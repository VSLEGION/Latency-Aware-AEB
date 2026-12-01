#!/usr/bin/env bash
# setup_wsl.sh — one-time environment setup on the laptop (WSL2 + RTX 5070 Ti).
# BUILD_SPEC Section 3. The 5070 Ti is Blackwell (compute 12.0): old CUDA builds
# will NOT see it. Keep the repo and data INSIDE the WSL filesystem (~/ms2m,
# ~/data/kitti), not under /mnt/c (cross-filesystem reads are very slow).
set -euo pipefail

ENV_NAME="ms2m"
PY_VERSION="3.11"
HERE="$(cd "$(dirname "$0")" && pwd)"

# 1. The Windows NVIDIA driver is shared into WSL — do NOT install a Linux driver.
#    Verify the GPU is visible before anything else.
if ! nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi fails inside WSL. Install/upgrade the Windows NVIDIA"
  echo "driver and ensure WSL2 GPU support, then re-run. Stopping."
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

# 2. Create a venv (or use conda). Python 3.11.
python3 -m venv "$HOME/${ENV_NAME}-venv"
# shellcheck disable=SC1091
source "$HOME/${ENV_NAME}-venv/bin/activate"
pip install --upgrade pip

# 3. PyTorch from the CUDA 12.8+ wheel index (Blackwell). Check pytorch.org for
#    the current command; this is the cu128 index at time of writing.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 4. The rest (ultralytics, tensorrt, onnx, ...).
pip install -r "${HERE}/requirements.txt"

# 5. Pre-download YOLO weights.
python - <<'PY'
from ultralytics import YOLO
for name in ["yolo11n", "yolo11s", "yolo11m"]:
    try:
        YOLO(f"{name}.pt"); print("fetched", name)
    except Exception as e:
        print("skip", name, e)
PY

# 6. Verify CUDA + a single predict, and record the environment.
mkdir -p results
python - <<'PY'
import torch, sys
ok = torch.cuda.is_available()
name = torch.cuda.get_device_name(0) if ok else "NO CUDA"
try:
    import tensorrt as trt; trt_v = trt.__version__
except Exception:
    trt_v = "not installed"
with open("results/env.txt", "w") as fh:
    fh.write(f"cuda_available={ok}\n")
    fh.write(f"gpu={name}\n")
    fh.write(f"torch={torch.__version__}\n")
    fh.write(f"tensorrt={trt_v}\n")
print(open("results/env.txt").read())
if not ok:
    sys.exit("CUDA not available — fix the driver / cu128 wheel before continuing")
PY
echo "Saved results/env.txt. Setup complete."

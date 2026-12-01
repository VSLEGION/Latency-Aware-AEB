#!/usr/bin/env bash
# run_all.sh — run every step end to end on the laptop (BUILD_SPEC Section 5).
# Assumes env/setup_wsl.sh has been run, the venv is active, and KITTI is at
# paths.data_root in configs/exp.yaml. Edit CONFIG / DATA_ROOT as needed.
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-configs/exp.yaml}
MODELS=(yolo11n yolo11s yolo11m)

echo "== braking math tests =="
pytest tests/ -q

echo "== Step 2: KITTI loader check =="
python -m src.kitti --data-root "$(python -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['paths']['data_root'])")" --samples 3 || true

echo "== Step 3a: build TensorRT engines (fp16 + int8) =="
python -m src.export_trt --config "$CONFIG" --precisions fp16 int8 || \
  echo "  (engine build failed — falling back to PyTorch fp16, dropping int8; see README)"

echo "== Step 3b: detections (3 models x available precisions) =="
for m in "${MODELS[@]}"; do
  for p in fp32 fp16 int8; do
    python -m src.detect --model "$m" --prec "$p" --config "$CONFIG" || \
      echo "  skip $m $p"
  done
done

echo "== Step 4: accuracy + detection horizon =="
python -m src.metrics --config "$CONFIG"

echo "== Step 5: latency — H1 laptop GPU (fp32/fp16/int8) =="
for m in "${MODELS[@]}"; do
  for p in fp32 fp16 int8; do
    python -m src.latency --model "$m" --prec "$p" --config "$CONFIG" \
      --device cuda:0 || echo "  skip $m $p"
  done
done
echo "== Step 5: latency — H2 cpu4 + H3 cpu2 (fp32 only) =="
for m in "${MODELS[@]}"; do
  python -m src.latency --model "$m" --prec fp32 --config "$CONFIG" \
    --device cpu --cpu-threads 4
  python -m src.latency --model "$m" --prec fp32 --config "$CONFIG" \
    --device cpu --cpu-threads 2
done

echo "== Step 6: braking analysis =="
python -m src.analyze --config "$CONFIG"

echo "== Phase B: ci / streaming / range routes =="
python -m src.bootstrap --config "$CONFIG"   || echo "  skip bootstrap"
python -m src.streaming_ap --config "$CONFIG" || echo "  skip streaming_ap"
python -m src.range_routes --config "$CONFIG" || echo "  skip range_routes"

echo "== Step 7: figures =="
python -m src.plots --results results --figures figures

echo "== Step 8: demo video =="
python -m src.demo --config "$CONFIG" --seq 0019 || echo "  skip demo"

echo "DONE. See results/ and figures/."

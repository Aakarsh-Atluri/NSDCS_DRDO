#!/bin/bash
# ==============================================================================
# Run YOLOX-Nano DPU Hardware Inference on AMD Kria KR260
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="${SCRIPT_DIR}/.."

XMODEL="${PKG_ROOT}/vitis_ai_quantize_compile/compile_result_yolox/yolox_nano_kr260.xmodel"
VIDEO="${PKG_ROOT}/sample_data/detection_vehicle.webm"
OUTPUT="detection_result.mp4"

echo "======================================================================"
echo " Launching YOLOX-Nano DPU Inference"
echo " • Model  : ${XMODEL}"
echo " • Video  : ${VIDEO}"
echo " • Output : ${OUTPUT}"
echo "======================================================================"

python3 "${SCRIPT_DIR}/app_yolox_dpu.py" \
    --xmodel "${XMODEL}" \
    --video "${VIDEO}" \
    --output "${OUTPUT}" \
    --conf 0.3 \
    --nms 0.45

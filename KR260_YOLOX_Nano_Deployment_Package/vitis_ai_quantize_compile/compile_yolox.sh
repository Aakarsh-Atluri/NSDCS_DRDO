#!/bin/bash
# ======================================================================
# Vitis AI Compiler Script — YOLOX-Nano for AMD Kria KR260 DPU
# ======================================================================
set -e

ARCH_JSON="arch.json"
OUTPUT_DIR="compile_result_yolox"
NET_NAME="yolox_nano_kr260"

echo "======================================================================"
echo " Vitis AI Graph Compiler (vai_c_xir) "
echo " Target Board : AMD Kria KR260 / KV260 (DPUCZDX8G B4096) "
echo "======================================================================"

QUANT_MODEL=$(find quantize_result_yolox -name "*deploy.xmodel" -o -name "*_int.xmodel" 2>/dev/null | head -n 1)

if [ -z "$QUANT_MODEL" ] || [ ! -f "$QUANT_MODEL" ]; then
    echo "ERROR: Quantized .xmodel file not found in quantize_result_yolox/"
    echo "       Please run: python quantize_yolox.py --quant_mode deploy"
    exit 1
fi

echo "• Quantized Model : $QUANT_MODEL"
echo "• Architecture    : $(cat $ARCH_JSON)"
echo "• Output Dir      : $OUTPUT_DIR"
echo "• Binary Output   : $OUTPUT_DIR/${NET_NAME}.xmodel"
echo "======================================================================"

mkdir -p "$OUTPUT_DIR"

vai_c_xir \
    -x "$QUANT_MODEL" \
    -a "$ARCH_JSON" \
    -o "$OUTPUT_DIR" \
    -n "$NET_NAME"

echo ""
echo "======================================================================"
echo "✓ COMPILATION COMPLETE!"
echo "Target DPU binary: $OUTPUT_DIR/${NET_NAME}.xmodel"
echo "======================================================================"

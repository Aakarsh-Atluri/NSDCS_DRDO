#!/bin/bash
# ======================================================================
# Vitis AI Compiler Script — Restormer for AMD Kria KV260 DPU
# ======================================================================
set -e

ARCH_JSON="vitis_ai/compile/arch.json"
OUTPUT_DIR="vitis_ai/compile_result"
NET_NAME="restormer_kv260"

echo "======================================================================"
echo " Vitis AI Graph Compiler (vai_c_xir) "
echo " Target Board : AMD Kria KV260 (DPUCZDX8G B4096) "
echo "======================================================================"

QUANT_MODEL=$(find vitis_ai/quantize_result -name "*.xmodel" 2>/dev/null | head -n 1)

if [ -z "$QUANT_MODEL" ] || [ ! -f "$QUANT_MODEL" ]; then
    echo "ERROR: Quantized .xmodel file not found in vitis_ai/quantize_result/"
    echo "       Please run: python vitis_ai/quantize/quantize_model.py --quant_mode deploy"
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

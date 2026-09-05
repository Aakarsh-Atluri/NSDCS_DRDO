#!/bin/bash
set -e

echo "========================================================"
echo " Starting End-to-End YOLOX-Nano Quantization & Compilation"
echo "========================================================"

# Activate vitis-ai environment
source /opt/vitis_ai/conda/etc/profile.d/conda.sh || true
conda activate vitis-ai-pytorch || true

cd /workspace/Kria_DPU_Deployment_Pipeline/vitis_ai_quantize_compile

# 1. Clean previous multi-subgraph artifacts
rm -rf quantize_result_yolox compile_result_yolox

# 2. Calibration pass (PTQ)
echo ""
echo ">>> Step 1/3: INT8 Calibration Pass..."
python quantize_yolox.py \
    --quant_mode calib \
    --model_path ../weights/yolox_nano.pth \
    --calib_dir /workspace/extracted_frames/detection/detection_vehicle \
    --output_dir quantize_result_yolox

# 3. Deploy pass
echo ""
echo ">>> Step 2/3: Deploy XIR Export..."
python quantize_yolox.py \
    --quant_mode deploy \
    --model_path ../weights/yolox_nano.pth \
    --output_dir quantize_result_yolox

# 4. Compile with vai_c_xir
echo ""
echo ">>> Step 3/3: Compiling to DPU Binary..."
sed -i 's/\r$//' compile_yolox.sh
bash compile_yolox.sh

echo ""
echo "========================================================"
echo "✓ SUCCESS! Compiled model saved to compile_result_yolox/"
echo "========================================================"

#!/bin/bash
# ==============================================================================
# Setup DPUCZDX8G B4096 Hardware Overlay on AMD Kria KR260 (Ubuntu 22.04)
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FW_DIR="/lib/firmware/xilinx/dpu_kr260"
SRC_FW="${SCRIPT_DIR}/../firmware"

echo "======================================================================"
echo " Setting up DPUCZDX8G B4096 Hardware Overlay on AMD Kria KR260"
echo "======================================================================"

echo "[1/4] Creating firmware directory: ${FW_DIR}..."
sudo mkdir -p "${FW_DIR}"

echo "[2/4] Copying firmware bitstream, metadata, and configuration..."
sudo cp "${SRC_FW}/dpu_kr260.bin" "${FW_DIR}/dpu_kr260.bin"
sudo cp "${SRC_FW}/dpu_kr260.xclbin" "${FW_DIR}/dpu_kr260.xclbin"
sudo cp "${SRC_FW}/shell.json" "${FW_DIR}/shell.json"

# Check if dtbo exists, or decompile and adjust base address
if [ -f "${FW_DIR}/dpu_kr260.dtbo" ]; then
    echo "  • Existing dtbo found. Ensuring address alignment at 0x80000000..."
    if command -v dtc &>/dev/null; then
        dtc -I dtb -O dts -o /tmp/dpu.dts "${FW_DIR}/dpu_kr260.dtbo" 2>/dev/null || true
        sed -i 's/8f000000/80000000/g' /tmp/dpu.dts 2>/dev/null || true
        sudo dtc -I dts -O dtb -o "${FW_DIR}/dpu_kr260.dtbo" /tmp/dpu.dts 2>/dev/null || true
    fi
fi

echo "[3/4] Configuring VART runtime (/etc/vart.conf & /usr/lib/dpu.xclbin)..."
sudo ln -sf "${FW_DIR}/dpu_kr260.xclbin" /usr/lib/dpu.xclbin
echo "firmware: /usr/lib/dpu.xclbin" | sudo tee /etc/vart.conf > /dev/null

echo "[4/4] Loading DPU into FPGA Programmable Logic via xmutil..."
sudo xmutil unloadapp 2>/dev/null || true
sudo xmutil loadapp dpu_kr260

echo ""
echo "======================================================================"
echo "✓ DPU Overlay Successfully Loaded to Slot 0!"
echo "  Run inference: bash run_inference.sh"
echo "======================================================================"

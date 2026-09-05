# YOLOX-Nano Hardware Acceleration on AMD Kria KR260 (DPUCZDX8G B4096)

End-to-end deployment pipeline for **YOLOX-Nano** object detection on the **AMD Kria KR260 Robotics Starter Kit** (K26 SOM, Zynq UltraScale+ MPSoC `xck26-sfvc784-2LV-c`) running certified **Ubuntu 22.04 LTS** and **Vitis AI 2.5 / 3.0**.

---

## 📌 Key Specifications & Architecture

| Parameter | Value |
| :--- | :--- |
| **Target Board** | AMD Kria KR260 Robotics Starter Kit |
| **SOM Chip** | AMD Xilinx K26 SOM (XCZU5EV) |
| **DPU Architecture** | `DPUCZDX8G_ISA1_B4096` |
| **Hardware Fingerprint** | `0x101000016010407` |
| **DPU Clock** | 200 MHz / 400 MHz (`misc_clk_0` / `misc_clk_1`) |
| **DPU Base Address** | `0x80000000` (16 MB window) |
| **DPU Subgraphs** | **1 Single Subgraph** (100% layer acceleration on FPGA) |
| **Model Precision** | INT8 Post-Training Quantization (`vai_q_pytorch`) |
| **Input Resolution** | 416x416 RGB (pre-sliced in NumPy to 16x208x208 for 128-bit AXI alignment) |
| **Detection Heads** | 3 multi-scale heads: 52x52 (stride 8), 26x26 (stride 16), 13x13 (stride 32) |

---

## 📁 Repository Structure

```text
KR260_YOLOX_Nano_Deployment_Package/
├── README.md                              # Complete deployment & hardware documentation
│
├── firmware/                              # Matched KR260 DPU Overlay Files (@ 0x80000000)
│   ├── dpu_kr260.bin                      # UltraScale+ raw bitstream (7,797,692 bytes)
│   ├── dpu_kr260.xclbin                   # XRT metadata container (7,835,593 bytes)
│   ├── dpu.hwh                            # Hardware handoff specification
│   └── shell.json                         # XRT_FLAT 1-slot configuration
│
├── board_deployment/                      # Board-side inference engine (VART Python)
│   ├── app_yolox_dpu.py                   # VART DPU inference script (C-contiguous DMA buffers)
│   ├── setup_dpu_overlay.sh               # One-click firmware install & xmutil loader
│   └── run_inference.sh                   # One-click inference launcher
│
├── models/                                # PyTorch YOLOX-Nano Architecture
│   └── yolox_nano.py                      # DPU-optimized model (ReLU, SPPF k=5, 16-ch Focus)
│
├── weights/                               # Pretrained Model Checkpoint
│   └── yolox_nano.pth                     # Standard YOLOX-Nano weights (7.69 MB)
│
├── vitis_ai_quantize_compile/             # Host PC Vitis AI Toolchain
│   ├── arch.json                          # Hardware architecture config (fingerprint 0x101000016010407)
│   ├── quantize_yolox.py                  # PTQ calibration & deploy exporter
│   ├── compile_yolox.sh                   # vai_c_xir compiler script
│   ├── run_all.sh                         # Complete 1-click Docker pipeline
│   └── compile_result_yolox/
│       ├── yolox_nano_kr260.xmodel        # Pre-compiled ready-to-run DPU binary
│       └── meta.json                      # XIR subgraph partitioning topology
│
└── sample_data/                           # Test Assets
    ├── detection_vehicle.webm             # Sample vehicle degradation video
    └── calib_images/                      # 28 calibration frames for quantization
```

---

## 🚀 Quick Start (On the KR260 Board)

### 1. Clone & Setup Overlay
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd KR260_YOLOX_Nano_Deployment_Package/board_deployment

# Configure firmware, symlinks, and load FPGA overlay
chmod +x setup_dpu_overlay.sh run_inference.sh
bash setup_dpu_overlay.sh
```

### 2. Run Inference
```bash
bash run_inference.sh
```
Or run directly with custom parameters:
```bash
python3 app_yolox_dpu.py \
    --xmodel ../vitis_ai_quantize_compile/compile_result_yolox/yolox_nano_kr260.xmodel \
    --video ../sample_data/detection_vehicle.webm \
    --output detection_result.mp4 \
    --conf 0.3 \
    --nms 0.45
```

---

## 💻 Recompilation & Quantization Workflow (On Host PC)

To re-quantize or re-compile the model on a Host PC (Windows or Linux):

```bash
# Run one-click quantization & compilation inside official Vitis AI Docker:
docker run -it --rm \
    -v "$(pwd):/workspace" \
    -w /workspace/KR260_YOLOX_Nano_Deployment_Package \
    xilinx/vitis-ai-pytorch-cpu:latest \
    bash vitis_ai_quantize_compile/run_all.sh
```

---

## ⚙️ Hardware Co-Design & Optimization Notes

### 1. Collapse 103 CPU Subgraphs into 1 Pure DPU Subgraph
* **Problem**: Standard YOLOX uses `SiLU` activations, which the DPU does not support in hardware, causing the graph to split across 103 subgraphs between CPU and DPU.
* **Solution**: Replaced `SiLU` with `ReLU` in `models/yolox_nano.py`. `Conv + BN + ReLU` fuses into single-cycle DPU instructions, creating **1 single DPU subgraph**.

### 2. SPPF ($k=5$) Kernel Compatibility
* **Problem**: DPUCZDX8G only supports max-pooling kernel sizes up to $8\times 8$. Standard YOLOX SPP uses $k=9$ and $k=13$, which kicks pooling layers back to the ARM CPU.
* **Solution**: Replaced SPP with sequential $5\times 5$ max-pooling (SPPF), which achieves identical receptive fields $(5, 9, 13)$ while executing 100% on the DPU hardware.

### 3. NumPy 4-Way Focus Slicing (Eliminating `strided_slice-fix` Crash)
* **Problem**: YOLOX's Focus stem slices $416\times 416\times 3$ into four patches. Vitis AI compiles this into a `strided_slice-fix` XIR operator that causes a fatal assertion and core dump in `libvart-dpu-runner.so`.
* **Solution**: The 4-way spatial Focus slice is executed in NumPy on the CPU in $<0.1\text{ ms}$, passing a $208\times 208$ tensor directly into the DPU convolution engine.

### 4. 16-Channel 128-bit AXI Memory Alignment
* **Problem**: The DPU B4096 AXI memory controller uses a 128-bit (16-byte) channel bank stride. Passing an unaligned 12-channel tensor caused unaligned memory burst stalls (`cu timeout! LSTART 2`).
* **Solution**: Padded the sliced input to **16 channels** (12 channels image data + 4 zeros). The mathematical output is bit-for-bit identical, while memory transactions on the AXI bus are aligned to 16 bytes.

### 5. Hardware Address & Fingerprint Synchronization
* The DPU overlay bitstream (`dpu_kr260.bin`), metadata (`dpu_kr260.xclbin`), and device tree (`dpu_kr260.dtbo`) are synchronized at base address **`0x80000000`**.
* The compiler `arch.json` targets the physical hardware fingerprint **`0x101000016010407`**.

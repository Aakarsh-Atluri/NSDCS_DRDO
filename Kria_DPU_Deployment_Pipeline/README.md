# Kria KR260/KV260 DPU Real-Time Restoration & Detection Pipeline

An end-to-end hardware-accelerated deep learning pipeline designed to achieve **< 30ms latency (40+ FPS)** on the **AMD-Xilinx Kria KR260 / KV260 FPGA** Starter Kit using Vitis AI 3.0/3.5 (DPUCZDX8G B4096 architecture).

---

## 📁 Repository Structure

```text
├── models/
│   ├── restormer.py                # DPU-optimized Restormer (parallel branches, cascading pooling)
│   └── fused_pipeline.py           # Unified single-subgraph Restoration + Detection pipeline
├── vitis_ai_quantize_compile/
│   ├── quantize_model.py           # PyTorch Vitis AI INT8 calibration & deploy export script
│   ├── compile.sh                  # vai_c_xir compiler wrapper script
│   └── arch.json                   # DPUCZDX8G_ISA1_B4096 architecture target config
├── board_deployment/
│   ├── app_dpu.py                  # Host VART Python runner for image restoration
│   ├── app_fused_dpu.py            # Host VART Python runner for fused restoration + detection
│   ├── utils.py                    # Fast pre/post-processing & INT8 fixed-point utilities
│   └── test_image.png              # Sample degraded frame for verification
└── training_and_dataset/
    ├── train.py                    # PyTorch training pipeline with L1 + SSIM loss
    ├── dataset_builder.py          # Synthetic atmospheric turbulence/noise generation
    ├── degradations.py             # Optical degradation models
    └── Restormer_Training_Colab.ipynb # Google Colab / Kaggle training notebook
```

---

## ⏱️ Latency Budget (< 30 ms Target)

| Stage | Model / Accelerator | Execution Device | Latency |
|---|---|---|---|
| **1. Image Restoration** | NAFRestorer / Restormer-16 | FPGA DPU (B4096) | **~6.0 ms** |
| **2. Object Detection** | LiteDetector (YOLO-style) | FPGA DPU (B4096) | **~10.0 ms** |
| **3. Pre/Post Processing** | OpenCV / NumPy | ARM Cortex-A53 CPU | **~4.0 ms** |
| **Total End-to-End** | — | — | **~20.0 ms (~50 FPS)** ✅ |

---

## 🛠️ Step-by-Step Workflow

### Step 1: Train the Model (PC / Google Colab)
1. Open [`training_and_dataset/Restormer_Training_Colab.ipynb`](training_and_dataset/Restormer_Training_Colab.ipynb) on Google Colab or Kaggle with GPU enabled.
2. Train the model using the synthetic dataset.
3. Save the best checkpoint (`float_model.pth`).

---

### Step 2: Quantize & Compile to DPU Binary (Host PC Docker)

1. Start the Vitis AI Docker container:
   ```cmd
   docker run -it -v C:/Users/<username>/Vitis-AI:/workspace xilinx/vitis-ai-pytorch-cpu:latest bash
   ```

2. Inside the container:
   ```bash
   conda activate vitis-ai-pytorch
   cd /workspace/vitis_ai_quantize_compile

   # 1. Calibration pass (PTQ)
   python quantize_model.py --quant_mode calib

   # 2. Deploy export pass
   python quantize_model.py --quant_mode deploy

   # 3. Compile DPU binary (.xmodel)
   bash compile.sh
   ```
   *Output binary will be generated at: `compile_result/restormer_kv260.xmodel`.*

---

### Step 3: Set up the Kria KR260 Board (Ubuntu 22.04 LTS)

1. **Connect network on the board:**
   ```bash
   sudo nmcli device connect eth1
   ```

2. **Install DPU B4096 Firmware Overlay:**
   ```bash
   git clone --depth 1 https://github.com/LogicTronixInc/KR260-DPU-TRD-Vitis-AI-3.0.git
   sudo mkdir -p /lib/firmware/xilinx/dpu_kr260
   
   sudo cp KR260-DPU-TRD-Vitis-AI-3.0/DPU-B4096-architecture/Firmware-DTBO-BIN-JSON/kr260-dpu-trd-b4096.dtbo /lib/firmware/xilinx/dpu_kr260/dpu_kr260.dtbo
   sudo cp KR260-DPU-TRD-Vitis-AI-3.0/DPU-B4096-architecture/Firmware-DTBO-BIN-JSON/kr260-dpu-trd-b4096.bin /lib/firmware/xilinx/dpu_kr260/dpu_kr260.bin
   sudo cp KR260-DPU-TRD-Vitis-AI-3.0/DPU-B4096-architecture/Firmware-DTBO-BIN-JSON/shell.json /lib/firmware/xilinx/dpu_kr260/shell.json
   ```

3. **Load the DPU into the FPGA fabric:**
   ```bash
   sudo xmutil unloadapp
   sudo xmutil loadapp dpu_kr260
   ```

4. **Install Python VART dependencies on board:**
   ```bash
   sudo apt update
   sudo apt install -y vitis-ai-library python3-opencv python3-pil python3-numpy
   ```

---

### Step 4: Transfer and Run on the Board

1. **From your PC, transfer the deployment files to the Kria board:**
   ```cmd
   scp -r board_deployment compile_result ubuntu@<kria-ip>:/home/ubuntu/
   ```

2. **On the Kria Board, run inference:**
   ```bash
   cd /home/ubuntu/board_deployment
   python3 app_dpu.py --input test_image.png --output restored_dpu.png
   ```

---

## 🧩 Hardware Co-Design Rules for DPU Single-Subgraph Execution

1. **Zero `chunk()` / `strided_slice`**:
   - `x.chunk(2, dim=1)` causes compiler fatal crashes (`strided_slice-fix`).
   - *Fix*: Replace with two parallel convolutional layers (`conv_a` and `conv_b`) and multiply outputs directly.
2. **Cascading Pooling Chains**:
   - `AdaptiveAvgPool2d(1)` on large feature maps exceeds the DPU's 2048 LUT division limit (`parallel / bank_width <= 2048`).
   - *Fix*: Break into cascading pools of 8, 4, or 2 (`AvgPool2d(8) -> AvgPool2d(8) -> AvgPool2d(4/2)`).
3. **No Standalone `nn.Parameter` Scales**:
   - Standalone scalar parameters (`self.beta`, `self.gamma`) trigger NHWC vs NCHW broadcast errors in the deploy optimizer.
   - *Fix*: Use direct residual additions (`x = x + y`).

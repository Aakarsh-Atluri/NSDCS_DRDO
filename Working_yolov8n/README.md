# Working YOLOv8n Package for AMD Kria KR260 DPU

Everything in this folder is verified and working live on the KR260 DPU.

## Folder Contents

### 1. Board Deployment Files (What runs on the KR260)
- `models/yolov8n_kr260_relu.xmodel` (4.3 MB): Compiled INT8 DPU hardware binary (1 monolithic DPU subgraph, 0 CPU fallback).
- `app_yolov8_live_ethernet.py`: Ingests laptop camera stream, executes DPU hardware inference, serves annotated video on port 5000.
- `app_yolov8_dpu.py`: Standalone single-image/video inference test script.

### 2. Laptop Streaming Files (What runs on Laptop)
- `laptop_camera_streamer.py`: Captures webcam, streams HTTP MJPEG to `http://192.168.10.1:8080/video_feed`.

### 3. Model Architecture & Weights (For your friend to train/fine-tune)
- `yolov8n.py`: DPUCZDX8G-optimized PyTorch model definition (custom C2f ChannelSlice, decoupled heads, native ReLU).
- `weights/yolov8n_relu_best_ultralytics.pt` (6.5 MB): Ultralytics fine-tuned checkpoint (mAP50=0.690 on COCO128).
- `weights/yolov8n_relu_finetuned_statedict.pth` (12.2 MB): Clean PyTorch state dictionary without pickled dependencies.
- `train_yolov8n_relu_coco.py`: Complete training script ready for full COCO 2017 training or further fine-tuning.

---

## Instructions for your Friend: How to Train / Fine-tune

Your friend can do either:

### Option A: Fine-tune from our current weights (Faster, ~10-25 epochs)
```python
import torch.nn as nn
from ultralytics import YOLO
import ultralytics.nn.modules.conv as conv_module

# 1. Force ReLU globally
conv_module.Conv.default_act = nn.ReLU()

# 2. Load our current checkpoint
model = YOLO('weights/yolov8n_relu_best_ultralytics.pt')

# 3. Fine-tune on custom dataset or COCO
results = model.train(
    data='coco.yaml',      # or your custom dataset.yaml
    epochs=25,
    imgsz=640,
    batch=32,
    device=0,
    optimizer='AdamW',
    lr0=0.001,
    project='runs/finetune',
    name='relu_finetuned'
)

# 4. Export pure state_dict for Vitis AI
best_model = YOLO('runs/finetune/relu_finetuned/weights/best.pt')
torch.save(best_model.model.state_dict(), 'weights/yolov8n_relu_finetuned_statedict.pth')
```

### Option B: Retrain from scratch on full COCO (Highest accuracy, 100 epochs)
Run the ready script:
```bash
python train_yolov8n_relu_coco.py
```
This automatically handles dataset download, training, validation, and exports the clean `.pth` file ready for Vitis AI!

#!/usr/bin/env python3
"""
YOLOv8n ReLU — Full COCO Training for KR260 DPU
Run on Lightning AI Studio with GPU.

Usage:
    python train_yolov8n_relu_coco.py
"""

import torch
import torch.nn as nn
import os
import shutil

# ============================================================
# Step 1: Install & Patch
# ============================================================
print("=" * 70)
print(" YOLOv8n ReLU — Full COCO 2017 Training")
print("=" * 70)

# Verify GPU
assert torch.cuda.is_available(), "No GPU! Enable GPU in Lightning AI Studio settings."
gpu_name = torch.cuda.get_device_name(0)
gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1024**3
print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")

# Check disk
total, used, free = shutil.disk_usage("/")
print(f"Disk: {free/1024**3:.1f} GB free / {total/1024**3:.1f} GB total")

from ultralytics import YOLO
import ultralytics.nn.modules.conv as conv_module

# CRITICAL: Replace SiLU with ReLU BEFORE model creation
conv_module.Conv.default_act = nn.ReLU()
print(f"Activation patched: {conv_module.Conv.default_act}")

# ============================================================
# Step 2: Load model and verify activations
# ============================================================
model = YOLO('yolov8n.pt')

silu_count = sum(1 for _, m in model.model.named_modules() if isinstance(m, nn.SiLU))
relu_count = sum(1 for _, m in model.model.named_modules() if isinstance(m, nn.ReLU))
print(f"ReLU: {relu_count}, SiLU: {silu_count}")
assert silu_count == 0, "SiLU activations still present!"
print("All activations are ReLU ✓")

# ============================================================
# Step 3: Train on full COCO
# ============================================================
if gpu_mem >= 38:
    batch_size = 64
elif gpu_mem >= 20:
    batch_size = 48
elif gpu_mem >= 14:
    batch_size = 32
else:
    batch_size = 16

print(f"\nBatch size: {batch_size}")
print("Starting training...\n")

results = model.train(
    data='coco.yaml',
    epochs=100,
    imgsz=640,
    batch=batch_size,
    device=0,
    workers=8,
    patience=50,
    save=True,
    save_period=10,
    project='yolov8n_relu_coco',
    name='full_coco_train',
    exist_ok=True,
    pretrained=True,
    optimizer='AdamW',
    lr0=0.01,
    lrf=0.01,
    warmup_epochs=3,
    cos_lr=True,
    augment=True,
    mosaic=1.0,
    mixup=0.1,
    close_mosaic=10,
    seed=42,
    verbose=True,
)

# ============================================================
# Step 4: Validate
# ============================================================
print("\n" + "=" * 70)
print(" VALIDATION")
print("=" * 70)

conv_module.Conv.default_act = nn.ReLU()
best_path = 'yolov8n_relu_coco/full_coco_train/weights/best.pt'
best_model = YOLO(best_path)

val_results = best_model.val(
    data='coco.yaml', imgsz=640, batch=batch_size,
    device=0, workers=8, split='val',
)

print(f"\n  mAP50    : {val_results.box.map50:.4f}")
print(f"  mAP50-95 : {val_results.box.map:.4f}")
print(f"  Precision: {val_results.box.mp:.4f}")
print(f"  Recall   : {val_results.box.mr:.4f}")
print(f"\n  Official SiLU baseline: mAP50-95=0.370, mAP50=0.521")
print(f"  Our ReLU:               mAP50-95={val_results.box.map:.3f}, mAP50={val_results.box.map50:.3f}")

# ============================================================
# Step 5: Export pure state_dict for Vitis AI
# ============================================================
sd = best_model.model.state_dict()
output_path = 'yolov8n_relu_coco_fullytrained_statedict.pth'
torch.save(sd, output_path)

print(f"\nExported: {output_path}")
print(f"Keys: {len(sd)}, Size: {os.path.getsize(output_path)/1024/1024:.1f} MB")
print("\nDONE! Download this file and run through Vitis AI pipeline.")

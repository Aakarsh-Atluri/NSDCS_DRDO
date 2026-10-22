#!/usr/bin/env python3
"""
YOLOv8n Architecture Optimized for AMD/Xilinx Kria DPUCZDX8G B4096 (KR260 / KV260).

DPU Hardware Optimizations:
1. Native Activation: Supports ReLU (DPU-fused, 0 CPU fallback) and LeakyReLU (hardware slope 26/256 = 0.1015625).
2. Hardware-Legal C2f: Replaces unsupported dynamic chunk/strided_slice with dual channel-select convolution paths.
3. Pure Conv Feature Heads: Decouples detection heads into pure conv feature pyramids (P3, P4, P5),
   exporting raw [64 bbox distribution | 80 class logits] for single monolithic DPU execution.
"""

from __future__ import annotations
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# DPU LeakyReLU fixed-point hardware slope (26/256 = 0.1015625 per Xilinx PG338)
DPU_LEAKY_SLOPE = 26.0 / 256.0
REG_MAX = 16  # DFL bins per coordinate (4 coordinates * 16 = 64 box channels)


def make_act(act: str = "relu") -> nn.Module:
    """Create DPU-compatible activation function."""
    if act == "relu":
        return nn.ReLU(inplace=True)
    elif act in ("lrelu", "leaky"):
        return nn.LeakyReLU(DPU_LEAKY_SLOPE, inplace=True)
    elif act == "relu6":
        return nn.ReLU6(inplace=True)
    elif act == "silu":
        return nn.SiLU(inplace=True)
    else:
        return nn.ReLU(inplace=True)


def autopad(k: int, p: int | None = None) -> int:
    """Pad to 'same' shape outputs."""
    return k // 2 if p is None else p


class Conv(nn.Module):
    """Standard Convolution + BatchNorm + DPU-fused Activation block."""
    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, p: int | None = None, act: str = "relu"):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=0.001, momentum=0.03)
        self.act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Standard Darknet Bottleneck."""
    def __init__(self, c: int, shortcut: bool, act: str = "relu"):
        super().__init__()
        self.cv1 = Conv(c, c, 3, 1, act=act)
        self.cv2 = Conv(c, c, 3, 1, act=act)
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class ChannelSlice(nn.Module):
    """
    Frozen 1x1 convolution that extracts channels [start, end).
    Replaces torch.chunk / strided_slice (Op_type 18) with a DPU-legal Conv2d.
    """
    def __init__(self, c_in: int, start: int, end: int):
        super().__init__()
        c_out = end - start
        weight = torch.zeros(c_out, c_in, 1, 1)
        for i in range(c_out):
            weight[i, start + i, 0, 0] = 1.0
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight)


class C2f(nn.Module):
    """
    DPU-optimized C2f block replacing strided slice with channel-selection convolution.
    """
    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, e: float = 0.5, act: str = "relu"):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1, act=act)
        self.cv2 = Conv((2 + n) * self.c, c2, 1, 1, act=act)
        self.m = nn.ModuleList(Bottleneck(self.c, shortcut, act=act) for _ in range(n))
        self.slice0 = ChannelSlice(2 * self.c, 0, self.c)
        self.slice1 = ChannelSlice(2 * self.c, self.c, 2 * self.c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y = [self.slice0(x), self.slice1(x)]
        for block in self.m:
            y.append(block(y[-1]))
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast."""
    def __init__(self, c1: int, c2: int, k: int = 5, act: str = "relu"):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1, act=act)
        self.cv2 = Conv(c_ * 4, c2, 1, 1, act=act)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class Concat(nn.Module):
    """Concatenate tensors along channel dimension."""
    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(xs, 1)


class Detect(nn.Module):
    """
    Decoupled Detect Head producing raw feature maps:
    Each output: [Batch, 64 + num_classes, H, W]
      - Channels [0:64]: Box distribution logits (16 bins * 4 coordinates)
      - Channels [64:]: Class prediction logits
    DFL Softmax, Sigmoid, and NMS are processed on host CPU.
    """
    def __init__(self, nc: int = 80, ch: tuple[int, int, int] = (64, 128, 256), act: str = "relu"):
        super().__init__()
        self.nc = nc
        self.reg_max = REG_MAX
        c2 = max(16, ch[0] // 4, self.reg_max * 4)
        c3 = max(ch[0], min(self.nc, 100))
        box = 4 * self.reg_max

        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3, 1, act=act), Conv(c2, c2, 3, 1, act=act), nn.Conv2d(c2, box, 1))
            for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 3, 1, act=act), Conv(c3, c3, 3, 1, act=act), nn.Conv2d(c3, nc, 1))
            for x in ch
        )

    def forward(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
        return [torch.cat((self.cv2[i](x), self.cv3[i](x)), 1) for i, x in enumerate(xs)]


class YOLOv8n(nn.Module):
    """
    Complete YOLOv8n network structured for DPUCZDX8G single-subgraph compilation.
    Layer order exactly mirrors official Ultralytics YOLOv8n.
    """
    def __init__(self, num_classes: int = 80, act: str = "relu"):
        super().__init__()
        self.nc = num_classes
        self.act_type = act
        self.stride = (8, 16, 32)

        self.model = nn.ModuleList([
            Conv(3, 16, 3, 2, act=act),                   # 0  P1/2
            Conv(16, 32, 3, 2, act=act),                  # 1  P2/4
            C2f(32, 32, n=1, shortcut=True, act=act),      # 2
            Conv(32, 64, 3, 2, act=act),                  # 3  P3/8
            C2f(64, 64, n=2, shortcut=True, act=act),      # 4
            Conv(64, 128, 3, 2, act=act),                 # 5  P4/16
            C2f(128, 128, n=2, shortcut=True, act=act),    # 6
            Conv(128, 256, 3, 2, act=act),                # 7  P5/32
            C2f(256, 256, n=1, shortcut=True, act=act),    # 8
            SPPF(256, 256, k=5, act=act),                  # 9
            nn.Upsample(scale_factor=2.0, mode="nearest"), # 10
            Concat(),                                      # 11
            C2f(384, 128, n=1, shortcut=False, act=act),   # 12
            nn.Upsample(scale_factor=2.0, mode="nearest"), # 13
            Concat(),                                      # 14
            C2f(192, 64, n=1, shortcut=False, act=act),    # 15 P3 Head Input
            Conv(64, 64, 3, 2, act=act),                  # 16
            Concat(),                                      # 17
            C2f(192, 128, n=1, shortcut=False, act=act),   # 18 P4 Head Input
            Conv(128, 128, 3, 2, act=act),                # 19
            Concat(),                                      # 20
            C2f(384, 256, n=1, shortcut=False, act=act),   # 21 P5 Head Input
            Detect(self.nc, (64, 128, 256), act=act),      # 22 Detection Head
        ])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        y: list[torch.Tensor | None] = []
        for i, m in enumerate(self.model):
            if i == 11:
                x = m([x, y[6]])
            elif i == 14:
                x = m([x, y[4]])
            elif i == 17:
                x = m([x, y[12]])
            elif i == 20:
                x = m([x, y[9]])
            elif i == 22:
                x = m([y[15], y[18], y[21]])
            else:
                x = m(x)
            y.append(x if i in (4, 6, 9, 12, 15, 18, 21) else None)
        return x  # Returns [out_p3, out_p4, out_p5]


def load_yolov8n_weights(model: YOLOv8n, weights_path: str) -> tuple[int, int]:
    """
    Loads pretrained weights from Ultralytics .pt or pure state_dict .pth.
    Correctly matches keys and shapes into model.model.
    """
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        if hasattr(ckpt["model"], "state_dict"):
            src = ckpt["model"].float().state_dict()
        elif isinstance(ckpt["model"], dict):
            src = ckpt["model"]
        else:
            src = ckpt
    else:
        src = ckpt

    own = model.state_dict()
    copied = 0
    skipped = 0

    for k, v in src.items():
        # Normalize key name to match model.model.<index>.<param>
        key = k
        if not key.startswith("model."):
            key = f"model.{key}"

        if key in own and own[key].shape == v.shape:
            own[key].copy_(v)
            copied += 1
        else:
            skipped += 1

    model.load_state_dict(own)
    print(f"[INFO] Weights loaded: {copied} copied, {skipped} skipped (e.g. frozen buffers) from '{weights_path}'")
    return copied, skipped


def build_yolov8n(weights_path: str | None = None, num_classes: int = 80, act: str = "relu") -> YOLOv8n:
    """Builds YOLOv8n model and loads pretrained weights."""
    model = YOLOv8n(num_classes=num_classes, act=act)
    if weights_path and os.path.isfile(weights_path):
        load_yolov8n_weights(model, weights_path)
    return model


if __name__ == "__main__":
    m = build_yolov8n(act="relu")
    x = torch.zeros(1, 3, 640, 640)
    outs = m(x)
    print(f"[OK] Model forward pass success! Outputs: {[tuple(o.shape) for o in outs]}")

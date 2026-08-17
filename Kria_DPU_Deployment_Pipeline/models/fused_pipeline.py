import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# 1. DPU-LEGAL BUILDING BLOCKS
# ============================================================================

class ConvBNAct(nn.Module):
    """Conv -> BN (folds into conv at compile time) -> ReLU6.
    ReLU6 bounds activations to [0, 6], giving the Vitis AI quantizer a fixed,
    predictable dynamic range per layer.
    """
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, groups=1, act=True):
        super().__init__()
        p = k // 2 if p is None else p
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DPUSimplifiedPooling(nn.Module):
    """
    DPU-Compliant Global Pooling Chain.
    Replaces AdaptiveAvgPool2d(1) with a chain of AvgPool2d(8) / AvgPool2d(4) / AvgPool2d(2)
    to keep the pooling area under 2048 (the physical lookup table limit for DPU divisions).
    """
    def __init__(self, spatial_size):
        super().__init__()
        pools = []
        curr_size = spatial_size
        while curr_size > 1:
            if curr_size % 8 == 0:
                stride = 8
            elif curr_size % 4 == 0:
                stride = 4
            else:
                stride = 2
            pools.append(nn.AvgPool2d(kernel_size=stride, stride=stride))
            curr_size = curr_size // stride
        self.pool = nn.Sequential(*pools)

    def forward(self, x):
        return self.pool(x)


class SCA(nn.Module):
    """Simplified Channel Attention - DPU-legal stand-in for self-attention.
    GAP -> 1x1 conv -> hard-sigmoid -> channel-wise scale.
    hard-sigmoid = ReLU6(x + 3) / 6 (a piecewise-linear approx of sigmoid),
    built entirely from ReLU6 + add + mult, all native DPU ops.
    """
    def __init__(self, channels, spatial_size):
        super().__init__()
        self.pool = DPUSimplifiedPooling(spatial_size)
        self.fc = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.relu6 = nn.ReLU6(inplace=True)

    def forward(self, x):
        w = self.pool(x)
        w = self.fc(w)
        w = self.relu6(w + 3.0) / 6.0     # hard-sigmoid
        return x * w


class NAFBlock(nn.Module):
    """Direct DPU-legal replacement for your RestormerBlock (MDTA + GDFN).
    Same residual topology, same "global gating + local gated-FFN" intent,
    zero attention/softmax/normalize/matmul ops.
    
    Optimized for DPU: Uses parallel convolutional branches instead of chunk()
    to avoid compiling to unsupported strided_slice operations.
    """
    def __init__(self, channels, spatial_size, expansion=2.0):
        super().__init__()
        hidden = int(channels * expansion)
        hidden_half = hidden // 2

        # ---- replaces SimplifiedMDTA (parallel branches to avoid chunk/slice) ----
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv1_a = nn.Conv2d(channels, hidden_half, kernel_size=1, bias=True)
        self.dwconv1_a = nn.Conv2d(hidden_half, hidden_half, kernel_size=3, padding=1, groups=hidden_half, bias=True)
        self.conv1_b = nn.Conv2d(channels, hidden_half, kernel_size=1, bias=True)
        self.dwconv1_b = nn.Conv2d(hidden_half, hidden_half, kernel_size=3, padding=1, groups=hidden_half, bias=True)
        
        self.sca = SCA(hidden_half, spatial_size)
        self.conv1_out = nn.Conv2d(hidden_half, channels, kernel_size=1, bias=True)

        # ---- replaces SimplifiedGDFN (parallel branches to avoid chunk/slice) ----
        self.norm2 = nn.BatchNorm2d(channels)
        self.conv2_a = nn.Conv2d(channels, hidden_half, kernel_size=1, bias=True)
        self.dwconv2_a = nn.Conv2d(hidden_half, hidden_half, kernel_size=3, padding=1, groups=hidden_half, bias=True)
        self.conv2_b = nn.Conv2d(channels, hidden_half, kernel_size=1, bias=True)
        self.dwconv2_b = nn.Conv2d(hidden_half, hidden_half, kernel_size=3, padding=1, groups=hidden_half, bias=True)
        
        self.conv2_out = nn.Conv2d(hidden_half, channels, kernel_size=1, bias=True)

    def forward(self, x):
        y = self.norm1(x)
        y1 = self.dwconv1_a(self.conv1_a(y))
        y2 = self.dwconv1_b(self.conv1_b(y))
        y = y1 * y2  # gate (no chunk!)
        y = self.sca(y)
        y = self.conv1_out(y)
        x = x + y

        y = self.norm2(x)
        y1 = self.dwconv2_a(self.conv2_a(y))
        y2 = self.dwconv2_b(self.conv2_b(y))
        y = y1 * y2  # gate (no chunk!)
        y = self.conv2_out(y)
        x = x + y
        return x


# ============================================================================
# 2. RESTORATION NETWORK  (drop-in replacement for HardwareFriendlyRestormer)
# ============================================================================

class NAFRestorer(nn.Module):
    """Same 3-level U-Net topology as your notebook's HardwareFriendlyRestormer,
    NAFBlock instead of RestormerBlock. base_channels=32 recommended to leave 
    DPU DDR/BRAM headroom for the detector sharing the graph.
    """
    def __init__(self, in_channels=3, out_channels=3, base_channels=32,
                 num_blocks=(2, 2, 2)):
        super().__init__()
        c = base_channels
        self.intro = nn.Conv2d(in_channels, c, 3, padding=1, bias=True)

        # Encoder Level 1 (Spatial resolution: 256x256)
        self.enc1 = nn.Sequential(*[NAFBlock(c, spatial_size=256) for _ in range(num_blocks[0])])
        self.down1 = nn.Conv2d(c, c * 2, 3, stride=2, padding=1, bias=True)

        # Encoder Level 2 (Spatial resolution: 128x128)
        self.enc2 = nn.Sequential(*[NAFBlock(c * 2, spatial_size=128) for _ in range(num_blocks[1])])
        self.down2 = nn.Conv2d(c * 2, c * 4, 3, stride=2, padding=1, bias=True)

        # Bottleneck Stage (Level 3) (Spatial resolution: 64x64)
        self.bottleneck = nn.Sequential(*[NAFBlock(c * 4, spatial_size=64) for _ in range(num_blocks[2])])

        self.up2_conv = nn.Conv2d(c * 4, c * 2, 1, bias=True)
        # Decoder Level 2 (Spatial resolution: 128x128)
        self.dec2 = nn.Sequential(*[NAFBlock(c * 2, spatial_size=128) for _ in range(num_blocks[1])])

        self.up1_conv = nn.Conv2d(c * 2, c, 1, bias=True)
        # Decoder Level 1 (Spatial resolution: 256x256)
        self.dec1 = nn.Sequential(*[NAFBlock(c, spatial_size=256) for _ in range(num_blocks[0])])

        self.outro = nn.Conv2d(c, out_channels, 3, padding=1, bias=True)

    def forward(self, inp):
        x1 = self.intro(inp)
        x1e = self.enc1(x1)

        x2 = self.down1(x1e)
        x2e = self.enc2(x2)

        x3 = self.down2(x2e)
        x3b = self.bottleneck(x3)

        x3u = F.interpolate(x3b, scale_factor=2, mode='nearest')
        x2d = self.dec2(self.up2_conv(x3u) + x2e)

        x2u = F.interpolate(x2d, scale_factor=2, mode='nearest')
        x1d = self.dec1(self.up1_conv(x2u) + x1e)

        out = self.outro(x1d) + inp
        return torch.clamp(out, 0.0, 1.0)


# ============================================================================
# 3. DETECTION NETWORK (drop-in replacement for yolo11s / ultralytics)
# ============================================================================

class CSPLiteBlock(nn.Module):
    """Cheap CSP-style residual block, ReLU6 only."""
    def __init__(self, ch, n=1):
        super().__init__()
        self.blocks = nn.Sequential(*[
            nn.Sequential(ConvBNAct(ch, ch, k=1), ConvBNAct(ch, ch, k=3))
            for _ in range(n)
        ])

    def forward(self, x):
        return x + self.blocks(x)


class LiteDetector(nn.Module):
    """Single-stage anchor-based detector, DPU-legal ops only.
    3 output scales (stride 8/16/32) like YOLOv5/YOLO11 but with a plain
    conv backbone + PAN neck instead of C2k2/SiLU.
    """
    def __init__(self, in_channels=3, num_classes=5, width=32,
                 anchors_per_scale=3):
        super().__init__()
        w = width
        self.num_classes = num_classes
        self.na = anchors_per_scale
        no = num_classes + 5  # x,y,w,h,obj + classes

        # backbone
        self.stem = ConvBNAct(in_channels, w, k=3, s=2)          # /2
        self.stage1 = nn.Sequential(ConvBNAct(w, w * 2, s=2),    # /4
                                     CSPLiteBlock(w * 2, n=1))
        self.stage2 = nn.Sequential(ConvBNAct(w * 2, w * 4, s=2),  # /8  -> P3
                                     CSPLiteBlock(w * 4, n=2))
        self.stage3 = nn.Sequential(ConvBNAct(w * 4, w * 8, s=2),  # /16 -> P4
                                     CSPLiteBlock(w * 8, n=2))
        self.stage4 = nn.Sequential(ConvBNAct(w * 8, w * 16, s=2),  # /32 -> P5
                                     CSPLiteBlock(w * 16, n=1))

        # SPP with fixed small kernels (k<=8, s<=8). Sequential 5x5 pools approximate SPPF.
        self.spp_pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.spp_out = ConvBNAct(w * 16 * 4, w * 16, k=1)

        # PAN neck (top-down)
        self.reduce_p5 = ConvBNAct(w * 16, w * 8, k=1)
        self.merge_p4 = ConvBNAct(w * 8 * 2, w * 8, k=3)
        self.reduce_p4 = ConvBNAct(w * 8, w * 4, k=1)
        self.merge_p3 = ConvBNAct(w * 4 * 2, w * 4, k=3)

        # bottom-up
        self.down_p3 = ConvBNAct(w * 4, w * 4, k=3, s=2)
        self.merge_n4 = ConvBNAct(w * 4 + w * 8, w * 8, k=3)
        self.down_n4 = ConvBNAct(w * 8, w * 8, k=3, s=2)
        self.merge_n5 = ConvBNAct(w * 8 + w * 8, w * 16, k=3)

        # heads (plain conv, NO activation - sigmoid applied on CPU)
        self.head_p3 = nn.Conv2d(w * 4, self.na * no, 1)
        self.head_n4 = nn.Conv2d(w * 8, self.na * no, 1)
        self.head_n5 = nn.Conv2d(w * 16, self.na * no, 1)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        p3 = self.stage2(x)
        p4 = self.stage3(p3)
        p5 = self.stage4(p4)

        s1 = self.spp_pool(p5)
        s2 = self.spp_pool(s1)
        s3 = self.spp_pool(s2)
        p5 = self.spp_out(torch.cat([p5, s1, s2, s3], dim=1))

        u5 = self.reduce_p5(p5)
        u5_up = F.interpolate(u5, scale_factor=2, mode='nearest')
        n4 = self.merge_p4(torch.cat([u5_up, p4], dim=1))

        u4 = self.reduce_p4(n4)
        u4_up = F.interpolate(u4, scale_factor=2, mode='nearest')
        n3 = self.merge_p3(torch.cat([u4_up, p3], dim=1))

        d3 = self.down_p3(n3)
        m4 = self.merge_n4(torch.cat([d3, n4], dim=1))

        d4 = self.down_n4(m4)
        m5 = self.merge_n5(torch.cat([d4, u5], dim=1))

        out_p3 = self.head_p3(n3)   # stride 8   -> small objects
        out_p4 = self.head_n4(m4)   # stride 16
        out_p5 = self.head_n5(m5)   # stride 32  -> large objects
        return out_p3, out_p4, out_p5


# ============================================================================
# 4. FUSED PIPELINE
# ============================================================================

class FusedRestoreDetectNet(nn.Module):
    """
    ONE nn.Module, ONE forward(), ONE quantization pass, ONE compiled xmodel.
    Chains restoration and detection to guarantee a single DPU subgraph.
    """
    def __init__(self, restorer_channels=32, det_width=32, num_classes=5):
        super().__init__()
        self.restorer = NAFRestorer(base_channels=restorer_channels)
        self.detector = LiteDetector(in_channels=3, num_classes=num_classes,
                                      width=det_width)

    def forward(self, x):
        restored = self.restorer(x)                 # [B,3,H,W] in [0,1]
        p3, p4, p5 = self.detector(restored)         # raw detection logits
        return restored, p3, p4, p5

import torch
import torch.nn as nn

# ============================================================================
# Basic Blocks (Depthwise Separable Conv, Focus/Stem, CSPLayer)
# ============================================================================

class BaseConv(nn.Module):
    """Standard Convolution -> BatchNorm -> ReLU activation (DPU Native).
    Using ReLU allows Vitis AI to fuse Conv + BN + Act into a single hardware DPU cycle.
    SiLU is NOT supported by DPUCZDX8G and causes 100+ CPU fallback subgraphs!
    """
    def __init__(self, in_channels, out_channels, ksize, stride, groups=1, bias=False, act="relu"):
        super().__init__()
        pad = (ksize - 1) // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=ksize, stride=stride, padding=pad, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        if act == "relu":
            self.act = nn.ReLU(inplace=True)
        elif act == "lrelu":
            self.act = nn.LeakyReLU(0.1, inplace=True)
        elif act == "relu6":
            self.act = nn.ReLU6(inplace=True)
        else:
            self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConv(nn.Module):
    """Depthwise Conv followed by Pointwise Conv."""
    def __init__(self, in_channels, out_channels, ksize, stride=1, act="relu"):
        super().__init__()
        self.dconv = BaseConv(in_channels, in_channels, ksize=ksize, stride=stride, groups=in_channels, act=act)
        self.pconv = BaseConv(in_channels, out_channels, ksize=1, stride=1, groups=1, act=act)

    def forward(self, x):
        return self.pconv(self.dconv(x))


class Bottleneck(nn.Module):
    """Standard or Depthwise Bottleneck."""
    def __init__(self, in_channels, out_channels, shortcut=True, expansion=0.5, depthwise=False, act="relu"):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        Conv = DWConv if depthwise else BaseConv
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.conv2 = Conv(hidden_channels, out_channels, 3, stride=1, act=act)
        self.use_add = shortcut and in_channels == out_channels

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return x + y if self.use_add else y


class CSPLayer(nn.Module):
    """CSP bottleneck layer."""
    def __init__(self, in_channels, out_channels, n=1, shortcut=True, expansion=0.5, depthwise=False, act="relu"):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.conv2 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.conv3 = BaseConv(2 * hidden_channels, out_channels, 1, stride=1, act=act)
        module_list = [
            Bottleneck(hidden_channels, hidden_channels, shortcut, 1.0, depthwise, act=act)
            for _ in range(n)
        ]
        self.m = nn.Sequential(*module_list)

    def forward(self, x):
        x_1 = self.conv1(x)
        x_2 = self.conv2(x)
        x_1 = self.m(x_1)
        x = torch.cat((x_1, x_2), dim=1)
        return self.conv3(x)


class Focus(nn.Module):
    """Focus layer:
    Accepts 16-channel pre-sliced input [B, 16, H/2, W/2] to eliminate
    the XIR 'strided_slice-fix' operator AND provide 128-bit AXI memory alignment for DPUCZDX8G.
    """
    def __init__(self, in_channels=4, out_channels=16, ksize=1, stride=1, act="relu"):
        super().__init__()
        self.conv = BaseConv(16, out_channels, ksize, stride, act=act)

    def forward(self, x):
        if x.shape[1] == 16:
            return self.conv(x)
        if x.shape[1] == 12:
            pad = torch.zeros(x.shape[0], 4, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
            return self.conv(torch.cat([x, pad], dim=1))
        # Fallback if 3-channel input is passed
        patch_top_left = x[..., ::2, ::2]
        patch_bot_left = x[..., 1::2, ::2]
        patch_top_right = x[..., ::2, 1::2]
        patch_bot_right = x[..., 1::2, 1::2]
        pad = torch.zeros_like(patch_top_left[:, :1, :, :]).repeat(1, 4, 1, 1)
        x = torch.cat((patch_top_left, patch_bot_left, patch_top_right, patch_bot_right, pad), dim=1)
        return self.conv(x)


class SPPBottleneck(nn.Module):
    """Spatial Pyramid Pooling (DPU compliant: maxpool kernel <= 8).
    Sequential 5x5 maxpool (SPPF) produces receptive fields (5, 9, 13) mathematically
    equivalent to original YOLOX SPP, but uses only k=5 so it runs 100% on DPU!
    """
    def __init__(self, in_channels, out_channels, kernel_sizes=(5, 9, 13), act="relu"):
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.m = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        conv2_channels = hidden_channels * 4
        self.conv2 = BaseConv(conv2_channels, out_channels, 1, stride=1, act=act)

    def forward(self, x):
        x = self.conv1(x)
        m1 = self.m(x)
        m2 = self.m(m1)
        m3 = self.m(m2)
        return self.conv2(torch.cat([x, m1, m2, m3], dim=1))


# ============================================================================
# Backbone: CSPDarknet (Nano configuration: depth=0.33, width=0.25, depthwise=True)
# ============================================================================

class CSPDarknet(nn.Module):
    def __init__(self, dep_mul=0.33, wid_mul=0.25, depthwise=True, act="relu"):
        super().__init__()
        Conv = DWConv if depthwise else BaseConv
        base_channels = int(wid_mul * 64)       # 16 for nano
        base_depth = max(round(dep_mul * 3), 1) # 1 for nano

        self.stem = Focus(3, base_channels, ksize=3, act=act)

        self.dark2 = nn.Sequential(
            Conv(base_channels, base_channels * 2, 3, 2, act=act),
            CSPLayer(base_channels * 2, base_channels * 2, n=base_depth, depthwise=depthwise, act=act),
        )

        self.dark3 = nn.Sequential(
            Conv(base_channels * 2, base_channels * 4, 3, 2, act=act),
            CSPLayer(base_channels * 4, base_channels * 4, n=base_depth * 3, depthwise=depthwise, act=act),
        )

        self.dark4 = nn.Sequential(
            Conv(base_channels * 4, base_channels * 8, 3, 2, act=act),
            CSPLayer(base_channels * 8, base_channels * 8, n=base_depth * 3, depthwise=depthwise, act=act),
        )

        self.dark5 = nn.Sequential(
            Conv(base_channels * 8, base_channels * 16, 3, 2, act=act),
            SPPBottleneck(base_channels * 16, base_channels * 16, act=act),
            CSPLayer(base_channels * 16, base_channels * 16, n=base_depth, shortcut=False, depthwise=depthwise, act=act),
        )

    def forward(self, x):
        outputs = {}
        x = self.stem(x)
        x = self.dark2(x)
        x = self.dark3(x)
        outputs["dark3"] = x
        x = self.dark4(x)
        outputs["dark4"] = x
        x = self.dark5(x)
        outputs["dark5"] = x
        return outputs


# ============================================================================
# Neck: PAFPN (Path Aggregation Feature Pyramid Network)
# ============================================================================

class YOLOPAFPN(nn.Module):
    def __init__(self, depth=0.33, width=0.25, in_channels=(256, 512, 1024), depthwise=True, act="relu"):
        super().__init__()
        self.backbone = CSPDarknet(depth, width, depthwise=depthwise, act=act)
        self.in_channels = [int(width * c) for c in in_channels]
        Conv = DWConv if depthwise else BaseConv

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.lateral_conv0 = BaseConv(self.in_channels[2], self.in_channels[1], 1, 1, act=act)
        self.C3_p4 = CSPLayer(2 * self.in_channels[1], self.in_channels[1], round(3 * depth), False, depthwise=depthwise, act=act)

        self.reduce_conv1 = BaseConv(self.in_channels[1], self.in_channels[0], 1, 1, act=act)
        self.C3_p3 = CSPLayer(2 * self.in_channels[0], self.in_channels[0], round(3 * depth), False, depthwise=depthwise, act=act)

        self.bu_conv2 = Conv(self.in_channels[0], self.in_channels[0], 3, 2, act=act)
        self.C3_n3 = CSPLayer(2 * self.in_channels[0], self.in_channels[1], round(3 * depth), False, depthwise=depthwise, act=act)

        self.bu_conv1 = Conv(self.in_channels[1], self.in_channels[1], 3, 2, act=act)
        self.C3_n4 = CSPLayer(2 * self.in_channels[1], self.in_channels[2], round(3 * depth), False, depthwise=depthwise, act=act)

    def forward(self, input):
        out_features = self.backbone(input)
        x2 = out_features["dark3"]  # Stride 8
        x1 = out_features["dark4"]  # Stride 16
        x0 = out_features["dark5"]  # Stride 32

        fpn_out0 = self.lateral_conv0(x0)
        f_out0 = self.upsample(fpn_out0)
        f_out0 = torch.cat([f_out0, x1], 1)
        f_out0 = self.C3_p4(f_out0)

        fpn_out1 = self.reduce_conv1(f_out0)
        f_out1 = self.upsample(fpn_out1)
        f_out1 = torch.cat([f_out1, x2], 1)
        pan_out2 = self.C3_p3(f_out1)  # Stride 8 output

        p_out1 = self.bu_conv2(pan_out2)
        p_out1 = torch.cat([p_out1, fpn_out1], 1)
        pan_out1 = self.C3_n3(p_out1)  # Stride 16 output

        p_out0 = self.bu_conv1(pan_out1)
        p_out0 = torch.cat([p_out0, fpn_out0], 1)
        pan_out0 = self.C3_n4(p_out0)  # Stride 32 output

        return pan_out2, pan_out1, pan_out0


# ============================================================================
# Head: Decoupled Head (Classification, Regression, Objectness)
# ============================================================================

class YOLOXHead(nn.Module):
    def __init__(self, num_classes=80, width=0.25, in_channels=(256, 512, 1024), depthwise=True, act="relu"):
        super().__init__()
        self.n_anchors = 1
        self.num_classes = num_classes
        Conv = DWConv if depthwise else BaseConv

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        self.stems = nn.ModuleList()

        for ch in [int(width * c) for c in in_channels]:
            self.stems.append(BaseConv(ch, int(256 * width), 1, 1, act=act))
            self.cls_convs.append(nn.Sequential(
                Conv(int(256 * width), int(256 * width), 3, 1, act=act),
                Conv(int(256 * width), int(256 * width), 3, 1, act=act),
            ))
            self.reg_convs.append(nn.Sequential(
                Conv(int(256 * width), int(256 * width), 3, 1, act=act),
                Conv(int(256 * width), int(256 * width), 3, 1, act=act),
            ))
            self.cls_preds.append(nn.Conv2d(int(256 * width), self.n_anchors * self.num_classes, 1, 1, 0))
            self.reg_preds.append(nn.Conv2d(int(256 * width), 4, 1, 1, 0))
            self.obj_preds.append(nn.Conv2d(int(256 * width), self.n_anchors * 1, 1, 1, 0))

    def forward(self, xin):
        outputs = []
        for k, (cls_conv, reg_conv, x) in enumerate(zip(self.cls_convs, self.reg_convs, xin)):
            x = self.stems[k](x)
            cls_feat = cls_conv(x)
            cls_output = self.cls_preds[k](cls_feat)

            reg_feat = reg_conv(x)
            reg_output = self.reg_preds[k](reg_feat)
            obj_output = self.obj_preds[k](reg_feat)

            # Concatenate [reg (4), obj (1), cls (num_classes)] along channel dimension
            output = torch.cat([reg_output, obj_output, cls_output], 1)
            outputs.append(output)
            
        return outputs


# ============================================================================
# Complete YOLOX-Nano Model
# ============================================================================

class YOLOXNano(nn.Module):
    def __init__(self, num_classes=80):
        super().__init__()
        self.backbone = YOLOPAFPN(depth=0.33, width=0.25, depthwise=True, act="relu")
        self.head = YOLOXHead(num_classes=num_classes, width=0.25, depthwise=True, act="relu")

    def forward(self, x):
        fpn_outs = self.backbone(x)
        outputs = self.head(fpn_outs)
        return outputs

def build_yolox_nano(weights_path=None, num_classes=80):
    model = YOLOXNano(num_classes=num_classes)
    if weights_path:
        ckpt = torch.load(weights_path, map_location="cpu")
        state_dict = ckpt["model"] if "model" in ckpt else ckpt
        # Pad stem conv weights from 12 to 16 channels with zeros for AXI alignment
        for k in list(state_dict.keys()):
            if "stem.conv.conv.weight" in k:
                w = state_dict[k]
                if w.shape[1] == 12:
                    pad_w = torch.zeros(w.shape[0], 4, w.shape[2], w.shape[3], dtype=w.dtype)
                    state_dict[k] = torch.cat([w, pad_w], dim=1)
        model.load_state_dict(state_dict, strict=False)
        print(f"Loaded weights successfully from {weights_path}")
    return model

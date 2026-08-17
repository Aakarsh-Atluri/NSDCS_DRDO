import torch
import torch.nn as nn
import torch.nn.functional as F


class DPUSimplifiedAttention(nn.Module):
    """
    DPU-Friendly Channel & Spatial Attention.
    Replaces matrix multiplication (@) and Softmax with:
    - Squeeze-and-Excitation (SE) for Channel Attention
    - Depthwise Conv for Spatial Attention
    
    Result: Natively supported by DPU -> Compiles to exactly 1 DPU Subgraph!
    
    DPU-Compliant Pooling:
    Replaces AdaptiveAvgPool2d(1) with a chain of AvgPool2d(8) / AvgPool2d(4) / AvgPool2d(2)
    to keep the pooling area under 2048 (the physical lookup table limit for DPU divisions).
    """
    def __init__(self, channels, spatial_size):
        super().__init__()
        # Construct cascading pooling layers to stay under the 2048 division LUT limit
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
        
        self.channel_fc = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=True),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        channel_weights = self.channel_fc(self.pool(x))
        x_channel = x * channel_weights
        x_spatial = self.spatial_conv(x_channel)
        return x_spatial


class SimplifiedGDFN(nn.Module):
    """
    Gated Denoising Feed-forward Network (GDFN).
    
    DPU-Friendly Design:
    Uses two parallel branches instead of a single branch with chunk()
    to avoid compiling to unsupported strided_slice operations.
    """
    def __init__(self, channels, expansion_factor=2.0):
        super().__init__()
        hidden_channels = int(channels * expansion_factor)
        
        # Branch 1 (x1)
        self.project_in1 = nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=True)
        self.dwconv1 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, groups=hidden_channels, bias=True)
        
        # Branch 2 (x2)
        self.project_in2 = nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=True)
        self.dwconv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, groups=hidden_channels, bias=True)
        
        # Output projection
        self.project_out = nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True)
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x):
        x1 = self.dwconv1(self.project_in1(x))
        x2 = self.dwconv2(self.project_in2(x))
        gate = F.relu(x1) * x2
        # CONV+BN pattern — 100% foldable into Conv weights at export time!
        return self.norm(self.project_out(gate))


class RestormerBlock(nn.Module):
    """
    DPU-Optimized Restormer block: DPUSimplifiedAttention + SimplifiedGDFN.
    """
    def __init__(self, channels, spatial_size):
        super().__init__()
        self.attn = DPUSimplifiedAttention(channels, spatial_size)
        self.ffn = SimplifiedGDFN(channels)

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.ffn(x)
        return x


class HardwareFriendlyRestormer(nn.Module):
    """
    FPGA-Friendly 3-Level U-Net Restormer.
    """
    def __init__(self, in_channels=3, out_channels=3, base_channels=40, num_blocks=[2, 2, 2], num_heads=None):
        super().__init__()
        self.intro = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=True)
        
        # Encoder Level 1 (Spatial resolution: 256x256)
        self.encoder_level1 = nn.Sequential(
            *[RestormerBlock(base_channels, spatial_size=256) for _ in range(num_blocks[0])]
        )
        self.down1_2 = nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1, bias=True)
        
        # Encoder Level 2 (Spatial resolution: 128x128)
        self.encoder_level2 = nn.Sequential(
            *[RestormerBlock(base_channels * 2, spatial_size=128) for _ in range(num_blocks[1])]
        )
        self.down2_3 = nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1, bias=True)
        
        # Bottleneck Stage (Level 3) (Spatial resolution: 64x64)
        self.bottleneck = nn.Sequential(
            *[RestormerBlock(base_channels * 4, spatial_size=64) for _ in range(num_blocks[2])]
        )
        
        self.up2_conv = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=1, bias=True)
        # Decoder Level 2 (Spatial resolution: 128x128)
        self.decoder_level2 = nn.Sequential(
            *[RestormerBlock(base_channels * 2, spatial_size=128) for _ in range(num_blocks[1])]
        )
        
        self.up1_conv = nn.Conv2d(base_channels * 2, base_channels, kernel_size=1, bias=True)
        # Decoder Level 1 (Spatial resolution: 256x256)
        self.decoder_level1 = nn.Sequential(
            *[RestormerBlock(base_channels, spatial_size=256) for _ in range(num_blocks[0])]
        )
        
        self.outro = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1, bias=True)

    def forward(self, inp):
        x1 = self.intro(inp)
        x1_enc = self.encoder_level1(x1)
        x2 = self.down1_2(x1_enc)
        x2_enc = self.encoder_level2(x2)
        x3 = self.down2_3(x2_enc)
        x3_bot = self.bottleneck(x3)
        
        x3_up = F.interpolate(x3_bot, scale_factor=2, mode='nearest')
        x2_dec = self.decoder_level2(self.up2_conv(x3_up) + x2_enc)
        
        x2_up = F.interpolate(x2_dec, scale_factor=2, mode='nearest')
        x1_dec = self.decoder_level1(self.up1_conv(x2_up) + x1_enc)
        
        return self.outro(x1_dec) + inp

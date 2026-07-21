"""PC-Ghost building blocks for lightweight YOLO experiments (v2 — substitutive PConv)."""

import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv, GhostConv


class PConv(nn.Module):
    """Partial convolution — channel-preserving spatial mixing on a contiguous channel subset.

    Operates on dim channels:
      - dim_conv  = dim // n_div  (processed by Conv2d)
      - dim_untouched = dim - dim_conv  (identity pass-through)

    Input and output have the same channel count.
    Stride is always 1 — PConv is a feature-refinement op, not a spatial downsample.

    Reference: Chen et al., "Run, Don't Walk: Chasing Higher FLOPS for Faster Neural Networks",
              CVPR 2023.  https://doi.org/10.1109/CVPR52729.2023.01157
    """

    def __init__(self, dim, n_div=4, kernel_size=3, stride=1, activation=True):
        super().__init__()
        if dim < 1:
            raise ValueError("dim must be positive")
        if n_div < 1:
            raise ValueError("n_div must be positive")
        if stride != 1:
            raise ValueError("PConv stride must be 1 (PConv is a refinement op, downsample via cv1)")

        self.dim_conv = max(dim // n_div, 1)
        self.dim_untouched = dim - self.dim_conv
        padding = kernel_size // 2

        self.partial_conv = nn.Sequential(
            nn.Conv2d(self.dim_conv, self.dim_conv, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(self.dim_conv),
            nn.SiLU(inplace=True) if activation else nn.Identity(),
        )

    def forward(self, x):
        x1, x2 = torch.split(x, [self.dim_conv, self.dim_untouched], dim=1)
        x1 = self.partial_conv(x1)
        return torch.cat((x1, x2), dim=1)


class PCGhostConv(nn.Module):
    """Ghost convolution variant where the cheap branch is PConv (not DWConv 5×5).

    Architecture (v2, substitutive):
        cv1  (standard Conv)  -->  c_ channels  (channel compression + optional spatial)
        pconv (PConv on c_)  -->  c_ channels  (spatial refinement on 1/n_div subset)
        concat([cv1_out, pconv_out])  -->  2*c_ = c2 channels

    v2 vs v1 (additive):
        v1 added PConv on TOP of cv1+cv2(DW)  -->  +MACs  -->  9.2 GFLOPs (regression)
        v2 replaces the 5×5 DWConv cv2 with PConv  -->  ~30% FLOPs savings per layer
                                                         -->  GFLOPs reduction target

    External API mirrors GhostConv: (c1, c2, k=1, s=1, g=1, act=True, n_div=4).
    Existing YAML configs (yolo11n_pcghost_head.yaml etc.) work as-is.

    Reference for PConv: FasterNet (Chen et al., CVPR 2023).
    Reference for GhostConv: Efficient-AI-Backbones (Huawei Noah).
    """

    def __init__(self, c1, c2, k=1, s=1, g=1, act=True, n_div=4):
        super().__init__()
        c_ = c2 // 2
        self.cv1 = Conv(c1, c_, k, s, None, g, act=act)
        self.pconv = PConv(c_, n_div=n_div, kernel_size=3, stride=1, activation=act)

    def forward(self, x):
        y = self.cv1(x)
        z = self.pconv(y)
        return torch.cat((y, z), 1)

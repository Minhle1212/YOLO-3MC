"""Grouped Spatial Convolution (GSConv) — lightweight convolution for slim-neck YOLO detectors.

Applies standard convolution to half the channels and depthwise convolution to the other half,
then concatenates and shuffles. The result approaches the quality of standard convolution at
roughly half the FLOPs.

Reference: Li et al., "Slim-neck by GSConv: A Lightweight-Design for Real-time Detector
           Architectures", J. Real-Time Image Process. 21, 62 (2024).
           https://doi.org/10.1007/s11554-024-01436-6

Used in: GPC-YOLO (Sensors 25:1502, 2025) for neck downsample transitions.
"""

import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv, DWConv


class GSConv(nn.Module):
    """Grouped Spatial Convolution.

    Splits input channels into two halves:
      1. First half  -->  standard Conv (preserves dense cross-channel information)
      2. Second half -->  depthwise Conv (efficient spatial-only mixing)

    Both halves are concatenated and channel-shuffled, producing an output with the same
    channel count as a standard Conv. FLOPs are approximately 50% of a standard Conv
    for large channel counts (approaching 50% as c1 grows).

    Attributes:
        cv (Conv):     Standard conv on the first channel half.
        dw (DWConv):   Depthwise conv on the second channel half.
        shuffle (fn):  Channel shuffle function.
    """

    def __init__(self, c1, c2, k=3, s=1, g=1, act=True):
        """Initialize GSConv.

        Args:
            c1: Number of input channels.
            c2: Number of output channels.
            k:  Kernel size for both conv branches (default 3).
            s:  Stride (default 1, set s=2 for downsample positions).
            g:  Groups argument forwarded to the Conv branch.
            act: Activation (default True → SiLU).
        """
        super().__init__()
        c_ = c2 // 2
        self.cv = Conv(c1, c_, k, s, None, g, act=act)
        self.dw = DWConv(c_, c_, k, 1, act=act)

    @staticmethod
    def shuffle(x, g):
        """Channel shuffle: interleave channels from g groups.

        Reshapes (B, C, H, W) to (B, g, C//g, H, W), transposes to
        (B, C//g, g, H, W), then flattens back to (B, C, H, W).
        This mixes information across the g groups without extra FLOPs.
        """
        n, c, h, w = x.shape
        return x.view(n, g, c // g, h, w).permute(0, 2, 1, 3, 4).contiguous().view(n, c, h, w)

    def forward(self, x):
        x1 = self.cv(x)
        x2 = self.dw(x1)
        out = torch.cat((x1, x2), dim=1)
        n, c, h, w = out.shape
        # Use groups = 2 for the shuffle (two halves: standard + depthwise)
        return self.shuffle(out, 2)

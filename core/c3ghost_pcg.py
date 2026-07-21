"""GhostBottleneckPCG and C3GhostPCG — GhostNet with PCGhostConv instead of GhostConv.

GhostBottleneckPCG replaces the two GhostConv layers inside GhostBottleneck
(Huawei Noah) with PCGhostConv (PConv replaces the 5×5 DWConv). Saves ~30%
FLOPs per GhostConv = ~15% FLOPs per GhostBottleneck.

C3GhostPCG uses GhostBottleneckPCG instead of GhostBottleneck, making it a
drop-in replacement for Ultralytics' C3Ghost in YAML configs.

Reference: GhostBottleneck from Huawei Noah Efficient-AI-Backbones,
           modified per FasterNet-style PConv (Chen et al., CVPR 2023).
"""

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import DWConv, Conv

from core.pc_ghost import PCGhostConv


class GhostBottleneckPCG(nn.Module):
    """Ghost Bottleneck where GhostConv is replaced by PCGhostConv.

    Architecture (identical to GhostBottleneck from Huawei Noah):
        conv[0]: PCGhostConv(c1, c_, 1, 1)                   ← channel expansion
        conv[1]: DWConv(c_, c_, k, s) if s == 2 else Identity  ← spatial downsample
        conv[2]: PCGhostConv(c_, c2, 1, 1, act=False)         ← channel projection

    shortcut:
        DWConv(c1, c1, k, s) + Conv(c1, c2, 1, 1, act=False)  if s == 2
        Identity                                                        else

    FLOPs savings: 5×5 DWConv (9.8M MACs @c_=64) → PConv 3×3 on 1/4 channels
    (1.5M MACs @c_=64) = ~84% saving on that op, ~30% saving per GhostConv.
    """

    def __init__(self, c1, c2, k=3, s=1, n_div=4):
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            PCGhostConv(c1, c_, 1, 1, n_div=n_div),
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),
            PCGhostConv(c_, c2, 1, 1, act=False, n_div=n_div),
        )
        self.shortcut = (
            nn.Sequential(
                DWConv(c1, c1, k, s, act=False),
                Conv(c1, c2, 1, 1, act=False),
            )
            if s == 2
            else nn.Identity()
        )

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)


class C3GhostPCG(nn.Module):
    """C3 module using GhostBottleneckPCG instead of GhostBottleneck.

    Drop-in replacement for Ultralytics' C3Ghost.
    Use in YAML configs as `C3GhostPCG` instead of `C3Ghost`.
    Inherits the same forward() from C3 (no override needed).

    Args:
        c1: Input channels.
        c2: Output channels.
        n: Number of GhostBottleneckPCG blocks.
        shortcut: Pass through to parent (unused in C3Ghost, kept for API compat).
        g: Groups (unused in C3Ghost, kept for API compat).
        e: Expansion ratio.
        n_div: PConv channel-split ratio (default 4).

    Reference: C3Ghost from Ultralytics (ultralytics.nn.modules.block.C3Ghost).
    """

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, n_div=4):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(
            *(GhostBottleneckPCG(c_, c_, k=3, s=1, n_div=n_div) for _ in range(n))
        )

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))

"""Slim Detect head for ultra-lightweight YOLO models.

The stock Ultralytics Detect head has a hardcoded internal channel width of
``max(16, ch[0] // 4, reg_max * 4) == 64``, regardless of how narrow the backbone
is. For ultra-lightweight models with backbone channels in the 8-32 range, this
fixed 64-channel head dominates total GFLOPs (up to 90% in our measurements).

This module provides a slim variant where the internal head width scales with
the backbone's smallest input channel:

  c2_slim = max(min_head_ch, ch[0] // 2)    # default min_head_ch=16

This makes the head's cost proportional to the backbone's representational
capacity, restoring the intended efficiency of lightweight backbones.

The head's cv3 (classification branch) already uses DWConv + 1x1 Conv (slim) in
stock Ultralytics, so we only override cv2 (regression branch) width.

We inherit from the stock ``Detect`` class so Ultralytics' stride auto-build
code (``isinstance(m, Detect)`` check in DetectionModel._initialize_offsets)
correctly populates ``self.stride`` after a dummy forward pass — without this
inheritance, strides remain at [0, 0, 0] and the TAL assigner finds no
foreground anchors, leaving box_loss and dfl_loss at zero.

Reference:
    Stock YOLO Detect head from Ultralytics:
    https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/head.py
"""

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import DFL, Detect


class SlimDetect(Detect):
    """YOLO detection head with backbone-proportional internal channel width.

    Inherits from stock ``Detect`` so all Ultralytics bookkeeping (stride
    auto-build, bias_init, _predict_augment, etc.) works unchanged.

    Args:
        nc: number of classes.
        ch: tuple of input channels from each detection scale (e.g. (8, 16, 32)).
        min_head_ch: minimum internal channel width (default 16, never goes below this).
        reg_max: DFL channels (default 16).
        legacy: if True, use the legacy cls-branch layout (Conv-Conv-Conv);
                if False (default), use the modern DWConv-Conv layout.

    Notes:
        - cv2 (regression): 3x3 Conv -> 3x3 Conv -> 1x1 Conv (matches stock head).
        - cv3 (classification): DWConv -> 1x1 Conv -> DWConv -> 1x1 Conv -> 1x1 Conv (matches stock).
        - We override only the c2 (regression-branch internal width) calculation so the
          head can scale with the backbone's smallest channel. This is the efficiency win.
    """

    def __init__(self, nc: int = 80, ch: tuple = (), min_head_ch: int = 16, reg_max: int = 16, legacy: bool = False):
        # Initialize stock Detect first so all attributes (no, nl, stride, dfl, …)
        # are set up correctly. Then we rebuild cv2 with the slim channel width.
        super().__init__(nc=nc, ch=ch)
        # Override reg_max if requested (stock Detect hard-codes reg_max=16).
        if reg_max != 16:
            self.reg_max = reg_max
            self.no = nc + reg_max * 4
            self.dfl = DFL(reg_max) if reg_max > 1 else nn.Identity()

        # Slim internal channel widths that scale with the smallest input channel.
        # We deliberately ignore the stock formula (max(..., reg_max*4)=64) so the
        # head can shrink with the backbone. This is the key efficiency win.
        c2 = max(min_head_ch, ch[0] // 2)
        # Keep the stock c3 for classification: max(ch[0], min(nc, 100)) — the
        # classification branch is already slim (DWConv + 1x1 Conv), so widening
        # it here costs little but greatly helps BCE convergence on tiny UAVs.
        c3 = max(ch[0], min(nc, 100))

        # Rebuild cv2 (regression) with the slim internal width.
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
        # Rebuild cv3 (classification) with the stock width. We keep the modern
        # DWConv-based layout unless legacy=True is requested.
        self.cv3 = (
            nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, nc, 1)) for x in ch)
            if legacy
            else nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(Conv(x, x, 3, g=x), Conv(x, c3, 1)),
                    nn.Sequential(Conv(c3, c3, 3, g=c3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, nc, 1),
                )
                for x in ch
            )
        )
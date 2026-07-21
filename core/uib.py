"""Universal Inverted Bottleneck (UIB) block from MobileNetV4.

The UIB is a flexible building block introduced in MobileNetV4 (Qin et al., ECCV 2024)
that unifies several well-known blocks (Inverted Bottleneck, ConvNeXt, FFN) under
a single template. Its structure is parameterized by two optional depthwise
convolutions:

  - start_dw:  optional 3x3 depthwise conv BEFORE the 1x1 channel expansion
  - middle_dw: optional 3x3 (or 5x5) depthwise conv BETWEEN expansion and projection

Four useful instantiations:

  | start_dw | middle_dw | equivalent block                           |
  |----------|-----------|--------------------------------------------|
  |    0     |    3      | standard Inverted Bottleneck (MBV2 style)  |
  |    3     |    0      | ConvNeXt-style block                       |
  |    0     |    0      | FFN-style block (1x1 -> 1x1)               |
  |    3     |    3      | ExtraDW (MobileNetV4 novel contribution)   |

Reference:
    Qin et al., "MobileNetV4: Universal Models for the Mobile Ecosystem", ECCV 2024.
    https://arxiv.org/abs/2404.10518

This implementation is customized for tiny-UAV edge detection:

  - The `start_dw` flag enables an "ExtraDW" variant specifically at the high-
    resolution P2 stage, where it preserves fine spatial detail for sub-32-pixel
    UAV targets. Stock MobileNetV4 does not use start_dw at the shallow stages
    because ImageNet has no tiny-object constraints.

  - Channel widths and depth are intentionally reduced from stock MBV4 to fit the
    ultra-lightweight edge deployment budget (<= 1.2M params, <= 4.0 GFLOPs).
"""

import torch
import torch.nn as nn


def _make_divisible(v, divisor=8):
    """Round channel count to nearest multiple of `divisor` (Ultralytics convention)."""
    new_v = max(int(v + divisor // 2) // divisor * divisor, divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return int(new_v)


class LayerScale(nn.Module):
    """LayerScale from ConvNeXt (Liu et al., 2022) — learnable per-channel multiplier.

    Stabilises training of deep stacks of UIBs when channels are large.
    """

    def __init__(self, dim, init_value=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_value * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma.view(1, -1, 1, 1)


class UIB(nn.Module):
    """Universal Inverted Bottleneck block (MobileNetV4).

    Args:
        c1: input channels.
        c2: output channels.
        expand_ratio: channel expansion factor in the middle (default 4, MBV4 default).
        start_dw_ks: kernel size for the optional *start* depthwise conv (0 disables it).
        middle_dw_ks: kernel size for the optional *middle* depthwise conv (0 disables it).
        stride: stride of the spatial downsampling op (default 1).
        use_layer_scale: whether to apply ConvNeXt-style LayerScale on the output (default False).
        layer_scale_init: initial value for LayerScale gamma (default 1e-5).
        act: activation class (default nn.SiLU).

    Forward::

        x ──► [start_dw: optional 3x3 DW @ stride] (preserves c1 channels)
           ──► expand:   Conv2d 1x1 (c1 -> c_)
           ──► [middle_dw: optional 3x3 DW] (c_ channels)
           ──► project:  Conv2d 1x1 linear (c_ -> c2)
           ──► [LayerScale]
           ──► + shortcut (only if stride==1 and c1==c2)

    Notes:
        - All convs are followed by BatchNorm2d (no BN on the final 1x1 linear).
        - Channel expansion is applied to the MIDDLE feature map; the block
          output is `c2` channels (not `c1 * expand_ratio`). This matches
          Ultralytics' parser expectations where the first positional arg after
          the module name is `c2`.
    """

    default_act = nn.SiLU()  # mirrors ultralytics.nn.modules.Conv

    def __init__(
        self,
        c1,
        c2,
        expand_ratio=4,
        start_dw_ks=0,
        middle_dw_ks=3,
        stride=1,
        use_layer_scale=False,
        layer_scale_init=1e-5,
        act=True,
    ):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.expand_ratio = expand_ratio
        self.start_dw_ks = start_dw_ks
        self.middle_dw_ks = middle_dw_ks
        self.stride = stride

        activation_cls = self.default_act if act else nn.Identity()

        c_ = _make_divisible(c1 * expand_ratio)
        self.c_ = c_

        # Optional start depthwise (before channel expansion)
        if start_dw_ks > 0:
            padding = start_dw_ks // 2
            self.start_dw = nn.Sequential(
                nn.Conv2d(c1, c1, start_dw_ks, stride, padding, groups=c1, bias=False),
                nn.BatchNorm2d(c1),
                activation_cls,
            )
            # If start_dw handles stride, middle_dw stays at stride 1.
            self._stride_after_start = True
        else:
            self.start_dw = nn.Identity()
            self._stride_after_start = False

        # 1x1 channel expansion
        self.expand = nn.Sequential(
            nn.Conv2d(c1, c_, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_),
            activation_cls,
        )

        # Optional middle depthwise (between expansion and projection)
        if middle_dw_ks > 0:
            middle_stride = stride if not self._stride_after_start else 1
            padding = middle_dw_ks // 2
            self.middle_dw = nn.Sequential(
                nn.Conv2d(c_, c_, middle_dw_ks, middle_stride, padding, groups=c_, bias=False),
                nn.BatchNorm2d(c_),
                activation_cls,
            )
        else:
            self.middle_dw = nn.Identity()

        # 1x1 linear projection back to output channels (no activation)
        self.project = nn.Sequential(
            nn.Conv2d(c_, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
        )

        # Optional LayerScale on the output
        self.layer_scale = LayerScale(c2, init_value=layer_scale_init) if use_layer_scale else nn.Identity()

        # Shortcut: identity if same shape and stride==1, else None (no downsample shortcut)
        self.use_shortcut = (stride == 1) and (c1 == c2)
        if not self.use_shortcut:
            self.shortcut = None
        else:
            self.shortcut = nn.Identity()

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, LayerScale):
                # already initialised in __init__
                pass

    def forward(self, x):
        identity = x
        x = self.start_dw(x)
        x = self.expand(x)
        x = self.middle_dw(x)
        x = self.project(x)
        x = self.layer_scale(x)
        if self.shortcut is not None:
            x = x + identity
        return x
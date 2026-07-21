"""PConvConv: thin wrapper exposing PConv (FasterNet) with the standard
``(c1, c2, k, s, g, ...)`` module API expected by Ultralytics' parser.

Why a wrapper?
    ``PConv`` (FasterNet) is stride=1 and channel-preserving: it takes a
    single ``dim`` argument. Ultralytics' parser, however, expects every
    conv-flavored module to expose a ``(c1, c2, k, s, g, ...)`` signature so
    it can widen the channel count and forward stride/kwargs. To register
    PConv directly in custom YAMLs (without going through PCGhostConv's
    GhostConv half) we need a tiny wrapper that:

    - accepts ``(c1, c2, k=3, s=1, g=1, act=True, n_div=4)``,
    - delegates spatial mixing at the requested stride to a projection Conv
      (``proj``: ``Conv2d(c1, c2, k, s, padding=k//2)``),
    - delegates the *refinement* (FasterNet's actual contribution) to ``PConv``
      on the projected channels at stride=1.

This mirrors FasterNet's own design: a stride>0 standard Conv handles the
embed / merge, and PConv blocks at stride=1 handle the actual feature
refinement. The unit-of-savings is the inner ``PConv`` block, since its
3x3 conv fires on only ``dim // n_div`` channels.
"""

import torch.nn as nn

from core.pc_ghost import PConv


class PConvConv(nn.Module):
    """PConv with the standard ``Conv(c1, c2, k, s, g)`` signature.

    Layer anatomy::

        x ──► proj: Conv2d(c1, c2, k, s, k//2) + BN + SiLU   (handles stride & channel-mix)
           ──► pconv: PConv(c2, n_div=n_div, k=3, s=1)         (refines 1/n_div of channels)
           ──► out

    Spatial downsampling (``s > 1``) is absorbed by ``proj``; the inner
    ``PConv`` always runs at stride=1, consistent with FasterNet's design.
    """

    default_act = None  # set by Ultralytics parser to nn.SiLU etc.

    def __init__(self, c1, c2, k=3, s=1, g=1, act=True, n_div=4):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.k = k
        self.s = s
        self.g = g
        self.act = act
        self.n_div = n_div

        activation_cls = getattr(self.__class__, "default_act", None) or nn.SiLU(inplace=True)
        # Channel + stride handling
        self.proj = nn.Sequential(
            nn.Conv2d(c1, c2, k, s, k // 2, groups=g, bias=False),
            nn.BatchNorm2d(c2),
            activation_cls if act else nn.Identity(),
        )
        # Spatial refinement on c2 channels, 1/n_div of which are actually convolved.
        self.pconv = PConv(c2, n_div=n_div, kernel_size=3, stride=1, activation=act)
        # Initialise like nn.Conv2d for parity with Ultralytics Conv
        nn.init.kaiming_uniform_(self.proj[0].weight, a=5**0.5)

    def forward(self, x):
        x = self.proj(x)
        return self.pconv(x)

    def forward_fuse(self, x):
        """Forward path after BN folding (Conv.fuse() has folded BN into proj)."""
        # We approximate: PConv has its own internal BN that would still need
        # to be fused separately. For now just run the standard path.
        return self.forward(x)

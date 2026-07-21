"""
Normalized Wasserstein Distance (NWD) Loss for YOLO.
Implements NWD as a bbox regression loss, especially suited for small objects.

Based on:
"A Normalized Gaussian Wasserstein Distance for Tiny Object Detection"
(TOD-CNN, 2019)
"""

import torch
import torch.nn as nn


class NWDLoss(nn.Module):
    """
    Normalized Wasserstein Distance Loss (Improved Implementation).

    Treats bounding boxes as 2D Gaussian distributions and computes the
    Wasserstein-2 distance between them, normalized by target object size.
    """

    def __init__(self, eps=1e-7, reduction="mean"):
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred_boxes, target_boxes):
        pred_cx, pred_cy, pred_w, pred_h = pred_boxes.unbind(dim=-1)
        target_cx, target_cy, target_w, target_h = target_boxes.unbind(dim=-1)

        center_dist_sq = (pred_cx - target_cx) ** 2 + (pred_cy - target_cy) ** 2
        wh_dist_sq = ((pred_w - target_w) ** 2 + (pred_h - target_h) ** 2) / 4.0
        w2_sq = center_dist_sq + wh_dist_sq
        scale = torch.sqrt(target_w**2 + target_h**2 + self.eps)
        nwd_normalized = torch.sqrt(w2_sq.clamp_min(0.0)) / scale
        nwd_loss = 1.0 - torch.exp(-nwd_normalized)

        if self.reduction == "none":
            return nwd_loss
        if self.reduction == "sum":
            return nwd_loss.sum()
        if self.reduction == "mean":
            return nwd_loss.mean()
        raise ValueError(f"Unsupported reduction: {self.reduction}")

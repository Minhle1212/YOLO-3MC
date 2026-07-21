"""
Adaptive Hybrid Loss (AHL) for YOLO small-object detection.

Blends NWD and CIoU based on target box scale. Tiny objects receive stronger
NWD supervision, while larger objects rely more on CIoU.
"""

import torch
import torch.nn as nn

from core.loss_nwd import NWDLoss


class AdaptiveHybridLoss(nn.Module):
    """Blend NWD and CIoU according to target box scale."""

    def __init__(self, tau=1024.0, eps=1e-7, alpha_mode="exp", temperature=None):
        super().__init__()
        self.tau = float(tau)
        self.eps = eps
        self.alpha_mode = alpha_mode
        self.temperature = float(temperature) if temperature is not None else max(self.tau * 0.25, 1.0)
        self.nwd = NWDLoss(eps=eps, reduction="none")

    def compute_alpha(self, target_boxes, image_size=None):
        target_w = target_boxes[..., 2].clamp_min(self.eps)
        target_h = target_boxes[..., 3].clamp_min(self.eps)

        if image_size is not None:
            if not torch.is_tensor(image_size):
                image_size = target_boxes.new_tensor(image_size)
            image_size = image_size.to(device=target_boxes.device, dtype=target_boxes.dtype)
            if image_size.numel() != 2:
                raise ValueError("image_size must contain [height, width].")
            height, width = image_size[0], image_size[1]
            area = (target_w * width) * (target_h * height)
        else:
            area = target_w * target_h

        tau = area.new_tensor(self.tau)
        if self.alpha_mode == "exp":
            alpha = torch.exp(-area / tau.clamp_min(self.eps))
        elif self.alpha_mode == "sigmoid":
            temperature = area.new_tensor(self.temperature).clamp_min(self.eps)
            alpha = torch.sigmoid((tau - area) / temperature)
        elif self.alpha_mode == "linear":
            alpha = (1.0 - area / tau.clamp_min(self.eps)).clamp_(0.0, 1.0)
        else:
            raise ValueError(f"Unsupported alpha_mode: {self.alpha_mode}")

        return alpha.clamp_(0.0, 1.0), area

    def forward(self, pred_boxes, target_boxes, ciou_loss, image_size=None, return_details=False):
        nwd_loss = self.nwd(pred_boxes, target_boxes)
        alpha, area = self.compute_alpha(target_boxes, image_size=image_size)
        ciou_loss = ciou_loss.view(-1)
        hybrid_loss = alpha * nwd_loss + (1.0 - alpha) * ciou_loss

        if return_details:
            return hybrid_loss, alpha, nwd_loss, area
        return hybrid_loss

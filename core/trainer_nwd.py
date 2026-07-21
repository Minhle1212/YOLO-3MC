"""
Custom YOLO Trainer with NWD Loss integration.
"""

from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from ultralytics.cfg import DEFAULT_CFG
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.loss import BboxLoss, bbox2dist, v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model

from core.loss_nwd import NWDLoss


class NWDBboxLoss(BboxLoss):
    """Bbox loss that replaces CIoU with per-box NWD while preserving DFL."""

    def __init__(self, reg_max=16):
        super().__init__(reg_max)
        self.nwd = NWDLoss(reduction="none")

    @staticmethod
    def xyxy_to_xywh(boxes):
        x1, y1, x2, y2 = boxes.unbind(dim=-1)
        return torch.stack(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), dim=-1)

    def forward(
        self,
        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
        imgsz=None,
        stride=None,
    ):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)

        pred_xywh = self.xyxy_to_xywh(pred_bboxes[fg_mask])
        target_xywh = self.xyxy_to_xywh(target_bboxes[fg_mask])

        if imgsz is not None:
            scale = imgsz[[1, 0, 1, 0]]
            pred_xywh = pred_xywh / scale
            target_xywh = target_xywh / scale

        nwd_per_box = self.nwd(pred_xywh, target_xywh).unsqueeze(-1)
        loss_box = (nwd_per_box * weight).sum() / target_scores_sum

        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            if imgsz is None or stride is None:
                raise RuntimeError("NWDBboxLoss requires imgsz and stride when DFL is disabled.")
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist = pred_dist * stride
            pred_dist[..., 0::2] /= imgsz[1]
            pred_dist[..., 1::2] /= imgsz[0]
            loss_dfl = F.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True)
            loss_dfl = (loss_dfl * weight).sum() / target_scores_sum

        return loss_box, loss_dfl


class NWDDetectionLoss(v8DetectionLoss):
    """Ultralytics detection loss with NWD bbox regression."""

    def __init__(self, model):
        super().__init__(model)
        self.bbox_loss = NWDBboxLoss(self.reg_max).to(self.device)
        print("✅ Using NWD Loss (Normalized Wasserstein Distance)")


class NWDDetectionTrainer(DetectionTrainer):
    """Custom YOLO trainer that attaches NWD as the model criterion."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        super().__init__(cfg, overrides, _callbacks)

    @staticmethod
    def _attach_nwd_criterion(model):
        model.criterion = NWDDetectionLoss(model)

        def init_criterion(self):
            return self.criterion

        model.init_criterion = MethodType(init_criterion, model)
        return model

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        model.args = self.args
        return self._attach_nwd_criterion(model)

    def set_model_attributes(self):
        super().set_model_attributes()
        self._attach_nwd_criterion(unwrap_model(self.model))


def train_with_nwd(
    model_name,
    data_yaml,
    output_name,
    epochs=120,
    batch=32,
    imgsz=640,
    patience=50,
    device="cuda",
    **kwargs,
):
    overrides = {
        "model": model_name,
        "data": data_yaml,
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "patience": patience,
        "device": device,
        "project": str((Path.cwd() / "runs" / "detect").resolve()),
        "name": output_name,
        **kwargs,
    }
    trainer = NWDDetectionTrainer(overrides=overrides)
    trainer.train()
    return trainer

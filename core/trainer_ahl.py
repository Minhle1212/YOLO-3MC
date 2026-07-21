"""
Custom YOLO Trainer with Adaptive Hybrid Loss integration.
"""

from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from ultralytics.cfg import DEFAULT_CFG
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn import tasks as ultralytics_tasks
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss, bbox2dist, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.torch_utils import unwrap_model

from core.loss_ahl import AdaptiveHybridLoss
from core.pc_ghost import PCGhostConv
from core.gsconv import GSConv
from core.c3ghost_pcg import C3GhostPCG, GhostBottleneckPCG
from core.pconv_conv import PConvConv
from core.uib import UIB
from core.slim_head import SlimDetect


class AdaptiveHybridBboxLoss(BboxLoss):
    """Bbox loss that blends NWD and CIoU while preserving DFL."""

    def __init__(self, reg_max=16, tau=1024.0, alpha_mode="exp", temperature=None):
        super().__init__(reg_max)
        self.hybrid = AdaptiveHybridLoss(tau=tau, alpha_mode=alpha_mode, temperature=temperature)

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

        pred_boxes_fg = pred_bboxes[fg_mask]
        target_boxes_fg = target_bboxes[fg_mask]
        pred_xywh = self.xyxy_to_xywh(pred_boxes_fg)
        target_xywh = self.xyxy_to_xywh(target_boxes_fg)

        image_size = None
        if imgsz is not None:
            image_size = imgsz.to(device=pred_bboxes.device, dtype=pred_bboxes.dtype)
            scale = image_size[[1, 0, 1, 0]]
            pred_xywh = pred_xywh / scale
            target_xywh = target_xywh / scale

        ciou = bbox_iou(pred_boxes_fg, target_boxes_fg, xywh=False, CIoU=True).view(-1)
        ciou_loss = 1.0 - ciou.clamp(min=-1.0, max=1.0)
        hybrid_per_box = self.hybrid(pred_xywh, target_xywh, ciou_loss, image_size=image_size).unsqueeze(-1)
        loss_box = (hybrid_per_box * weight).sum() / target_scores_sum

        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            if imgsz is None or stride is None:
                raise RuntimeError("AdaptiveHybridBboxLoss requires imgsz and stride when DFL is disabled.")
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


class AdaptiveHybridDetectionLoss(v8DetectionLoss):
    """Ultralytics detection loss with adaptive NWD-CIoU bbox regression."""

    def __init__(self, model, tau=1024.0, alpha_mode="exp", temperature=None):
        super().__init__(model)
        self.bbox_loss = AdaptiveHybridBboxLoss(
            self.reg_max,
            tau=tau,
            alpha_mode=alpha_mode,
            temperature=temperature,
        ).to(self.device)


class PCGhostDetectionModel(DetectionModel):
    """DetectionModel that parses PCGhostConv directly using GhostConv-style channel semantics."""

    def __init__(self, cfg="yolo11n.yaml", ch=3, nc=None, verbose=True):
        original_parse_model = ultralytics_tasks.parse_model
        original_pcg = getattr(ultralytics_tasks, "PCGhostConv", None)
        original_gs = getattr(ultralytics_tasks, "GSConv", None)
        original_c3pcg = getattr(ultralytics_tasks, "C3GhostPCG", None)
        original_pc = getattr(ultralytics_tasks, "PConvConv", None)
        original_uib = getattr(ultralytics_tasks, "UIB", None)
        original_sd = getattr(ultralytics_tasks, "SlimDetect", None)

        def patched_parse_model(d, ch, verbose=True):
            import ast
            import contextlib

            import torch
            from ultralytics.nn.modules import (
                A2C2f,
                AConv,
                ADown,
                AIFI,
                Bottleneck,
                BottleneckCSP,
                C1,
                C2,
                C2PSA,
                C2f,
                C2fAttn,
                C2fCIB,
                C2fPSA,
                C3,
                C3Ghost,
                C3k2,
                C3TR,
                C3x,
                CBFuse,
                CBLinear,
                Classify,
                Concat,
                Conv,
                ConvTranspose,
                Detect,
                DWConv,
                DWConvTranspose2d,
                ELAN1,
                Focus,
                GhostBottleneck,
                GhostConv,
                HGBlock,
                HGStem,
                ImagePoolingAttn,
                Index,
                OBB,
                Pose,
                PSA,
                RepC3,
                RepNCSPELAN4,
                ResNetLayer,
                RTDETRDecoder,
                SCDown,
                SPP,
                SPPF,
                SPPELAN,
                Segment,
                TorchVision,
                WorldDetect,
                YOLOEDetect,
                YOLOESegment,
                v10Detect,
            )
            from ultralytics.nn.tasks import LOGGER
            from ultralytics.utils.ops import make_divisible
            from ultralytics.utils import colorstr

            legacy = True
            max_channels = float("inf")
            nc, act, scales = (d.get(x) for x in ("nc", "activation", "scales"))
            depth, width, kpt_shape = (d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape"))
            scale = d.get("scale")
            if scales:
                if not scale:
                    scale = tuple(scales.keys())[0]
                    LOGGER.warning(f"no model scale passed. Assuming scale='{scale}'.")
                depth, width, max_channels = scales[scale]

            if act:
                Conv.default_act = eval(act)
                if verbose:
                    LOGGER.info(f"{colorstr('activation:')} {act}")

            if verbose:
                LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")
            ch = [ch]
            layers, save, c2 = [], [], ch[-1]
            base_modules = frozenset(
                {
                    Classify,
                    Conv,
                    ConvTranspose,
                    GhostConv,
                    PCGhostConv,
                    PConvConv,
                    GSConv,
                    C3GhostPCG,
                    UIB,
                    Bottleneck,
                    GhostBottleneck,
                    SPP,
                    SPPF,
                    C2fPSA,
                    C2PSA,
                    DWConv,
                    Focus,
                    BottleneckCSP,
                    C1,
                    C2,
                    C2f,
                    C3k2,
                    RepNCSPELAN4,
                    ELAN1,
                    ADown,
                    AConv,
                    SPPELAN,
                    C2fAttn,
                    C3,
                    C3TR,
                    C3Ghost,
                    torch.nn.ConvTranspose2d,
                    DWConvTranspose2d,
                    C3x,
                    RepC3,
                    PSA,
                    SCDown,
                    C2fCIB,
                    A2C2f,
                }
            )
            repeat_modules = frozenset(
                {
                    BottleneckCSP,
                    C1,
                    C2,
                    C2f,
                    C3k2,
                    C2fAttn,
                    C3,
                    C3TR,
                    C3Ghost,
                    C3GhostPCG,
                    C3x,
                    RepC3,
                    C2fPSA,
                    C2fCIB,
                    C2PSA,
                    A2C2f,
                }
            )
            for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):
                m = (
                    getattr(torch.nn, m[3:])
                    if "nn." in m
                    else getattr(__import__("torchvision").ops, m[16:])
                    if "torchvision.ops." in m
                    else getattr(ultralytics_tasks, m)
                )
                for j, a in enumerate(args):
                    if isinstance(a, str):
                        with contextlib.suppress(ValueError):
                            args[j] = locals()[a] if a in locals() else ast.literal_eval(a)
                n = n_ = max(round(n * depth), 1) if n > 1 else n
                if m in base_modules:
                    c1, c2 = ch[f], args[0]
                    if c2 != nc:
                        c2 = make_divisible(min(c2, max_channels) * width, 8)
                    if m is C2fAttn:
                        args[1] = make_divisible(min(args[1], max_channels // 2) * width, 8)
                        args[2] = int(max(round(min(args[2], max_channels // 2 // 32)) * width, 1) if args[2] > 1 else args[2])

                    args = [c1, c2, *args[1:]]
                    if m in repeat_modules:
                        args.insert(2, n)
                        n = 1
                    if m is C3k2:
                        legacy = False
                        if scale in "mlx":
                            args[3] = True
                    if m is A2C2f:
                        legacy = False
                        if scale in "lx":
                            args.extend((True, 1.2))
                    if m is C2fCIB:
                        legacy = False
                elif m is AIFI:
                    args = [ch[f], *args]
                elif m in frozenset({HGStem, HGBlock}):
                    c1, cm, c2 = ch[f], args[0], args[1]
                    args = [c1, cm, c2, *args[2:]]
                    if m is HGBlock:
                        args.insert(4, n)
                        n = 1
                elif m is ResNetLayer:
                    c2 = args[1] if args[3] else args[1] * 4
                elif m is torch.nn.BatchNorm2d:
                    args = [ch[f]]
                elif m is Concat:
                    c2 = sum(ch[x] for x in f)
                elif m in frozenset({Detect, WorldDetect, YOLOEDetect, Segment, YOLOESegment, Pose, OBB, ImagePoolingAttn, v10Detect, SlimDetect}):
                    args.append([ch[x] for x in f])
                    if m is Segment or m is YOLOESegment:
                        args[2] = make_divisible(min(args[2], max_channels) * width, 8)
                    if m in {Detect, YOLOEDetect, Segment, YOLOESegment, Pose, OBB}:
                        m.legacy = legacy
                elif m is RTDETRDecoder:
                    args.insert(1, [ch[x] for x in f])
                elif m is CBLinear:
                    c2 = args[0]
                    c1 = ch[f]
                    args = [c1, c2, *args[1:]]
                elif m is CBFuse:
                    c2 = ch[f[-1]]
                elif m in frozenset({TorchVision, Index}):
                    c2 = args[0]
                    c1 = ch[f]
                    args = [*args[1:]]
                else:
                    c2 = ch[f]

                m_ = torch.nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)
                t = str(m)[8:-2].replace("__main__.", "")
                m_.np = sum(x.numel() for x in m_.parameters())
                m_.i, m_.f, m_.type = i, f, t
                if verbose:
                    LOGGER.info(f"{i:>3}{str(f):>20}{n_:>3}{m_.np:10.0f}  {t:<45}{str(args):<30}")
                save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
                layers.append(m_)
                if i == 0:
                    ch = []
                ch.append(c2)
            return torch.nn.Sequential(*layers), sorted(save)

        ultralytics_tasks.PCGhostConv = PCGhostConv
        ultralytics_tasks.GSConv = GSConv
        ultralytics_tasks.C3GhostPCG = C3GhostPCG
        ultralytics_tasks.C3GhostPCG = C3GhostPCG
        ultralytics_tasks.PConvConv = PConvConv
        ultralytics_tasks.UIB = UIB
        ultralytics_tasks.SlimDetect = SlimDetect
        ultralytics_tasks.parse_model = patched_parse_model
        try:
            super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        finally:
            ultralytics_tasks.parse_model = original_parse_model
            if original_pcg is None:
                delattr(ultralytics_tasks, "PCGhostConv")
            else:
                ultralytics_tasks.PCGhostConv = original_pcg
            if original_gs is None:
                delattr(ultralytics_tasks, "GSConv")
            else:
                ultralytics_tasks.GSConv = original_gs
            if original_c3pcg is None:
                delattr(ultralytics_tasks, "C3GhostPCG")
            else:
                ultralytics_tasks.C3GhostPCG = original_c3pcg
            if original_pc is None:
                delattr(ultralytics_tasks, "PConvConv")
            else:
                ultralytics_tasks.PConvConv = original_pc
            if original_uib is None:
                delattr(ultralytics_tasks, "UIB")
            else:
                ultralytics_tasks.UIB = original_uib
            if original_sd is None:
                delattr(ultralytics_tasks, "SlimDetect")
            else:
                ultralytics_tasks.SlimDetect = original_sd


class AdaptiveHybridDetectionTrainer(DetectionTrainer):
    """Custom YOLO trainer that attaches adaptive hybrid bbox regression."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        overrides = dict(overrides or {})
        self.ahl_settings = {
            "tau": overrides.pop("tiny_area", 1024.0),
            "alpha_mode": overrides.pop("alpha_mode", "exp"),
            "temperature": overrides.pop("alpha_temperature", None),
        }
        ultralytics_tasks.PCGhostConv = PCGhostConv
        ultralytics_tasks.GSConv = GSConv
        ultralytics_tasks.C3GhostPCG = C3GhostPCG
        ultralytics_tasks.C3GhostPCG = C3GhostPCG
        ultralytics_tasks.PConvConv = PConvConv
        ultralytics_tasks.UIB = UIB
        ultralytics_tasks.SlimDetect = SlimDetect
        super().__init__(cfg, overrides, _callbacks)

    def _criterion_kwargs(self):
        return self.ahl_settings

    def _attach_ahl_criterion(self, model):
        model.criterion = AdaptiveHybridDetectionLoss(model, **self._criterion_kwargs())

        def init_criterion(self):
            return self.criterion

        model.init_criterion = MethodType(init_criterion, model)
        return model

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = PCGhostDetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
        if weights:
            model.load(weights)
        model.args = self.args
        return self._attach_ahl_criterion(model)

    def set_model_attributes(self):
        super().set_model_attributes()
        self._attach_ahl_criterion(unwrap_model(self.model))


def train_with_ahl(
    model_name,
    data_yaml,
    output_name,
    epochs=120,
    batch=32,
    imgsz=640,
    patience=50,
    device="cuda",
    tiny_area=1024.0,
    alpha_mode="exp",
    alpha_temperature=None,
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
        "tiny_area": tiny_area,
        "alpha_mode": alpha_mode,
        "alpha_temperature": alpha_temperature,
        **kwargs,
    }
    trainer = AdaptiveHybridDetectionTrainer(overrides=overrides)
    trainer.train()
    return trainer

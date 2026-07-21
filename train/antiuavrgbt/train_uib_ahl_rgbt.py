"""Train UIB backbone YOLO-3MC on Anti-UAV-RGBT visible dataset.

This script mirrors the train_pcghost_ahl_rgbt.ipynb workflow but uses the
MobileNetV4-inspired UIB backbone with the SlimDetect head.

Training setup matches the IAAA2026 paper:
    - 120 epochs
    - batch 24
    - input 640
    - AdamW optimizer (YOLO's default for our setup)
    - NWD + CIoU adaptive hybrid loss (AHL)

Run as a notebook cell or directly:
    python train_uib_ahl_rgbt.py
"""

from datetime import datetime
from pathlib import Path

ROOT = Path.cwd().resolve()
if not (ROOT / "core").exists():
    for candidate in [ROOT, *ROOT.parents]:
        if (candidate / "core").exists() and (candidate / "configs").exists():
            ROOT = candidate
            break
if not (ROOT / "core").exists():
    raise FileNotFoundError("Could not locate the project root containing core/ and configs/.")
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

import importlib
import sys

import torch
from ultralytics import YOLO

DATASET_NAME = "antiuav_visible"
DATA_YAML = ROOT / "Anti-UAV-RGBT" / "yolo_dataset" / "dataset.yaml"
MODEL_CFG = ROOT / "configs" / "yolo11n_uib_backbone.yaml"
RUN_NAME = "uib_ahl_visible"
EPOCHS = 120
BATCH = 24
IMGSZ = 640
PATIENCE = 50
DEVICE = 0
WORKERS = 5
SEED = 42
PRETRAINED_WEIGHTS = None
TINY_AREA = 1024.0
ALPHA_MODE = "exp"
ALPHA_TEMPERATURE = None

print("Project root:", ROOT)
print("Dataset:", DATASET_NAME)
print("Dataset yaml:", DATA_YAML)
print("Model config:", MODEL_CFG)
print("Pretrained weights:", PRETRAINED_WEIGHTS, "(training from scratch)" if PRETRAINED_WEIGHTS is None else "")

if not DATA_YAML.exists():
    raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")
if not MODEL_CFG.exists():
    raise FileNotFoundError(f"Model config not found: {MODEL_CFG}")

import core.trainer_ahl as trainer_ahl
trainer_ahl = importlib.reload(trainer_ahl)
train_with_ahl = trainer_ahl.train_with_ahl
PCGhostDetectionModel = trainer_ahl.PCGhostDetectionModel

print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

model = PCGhostDetectionModel(str(MODEL_CFG), nc=1, ch=3)
model.info()

trainer = train_with_ahl(
    model_name=str(MODEL_CFG),
    data_yaml=str(DATA_YAML),
    output_name=RUN_NAME,
    epochs=EPOCHS,
    batch=BATCH,
    imgsz=IMGSZ,
    patience=PATIENCE,
    device=DEVICE,
    workers=WORKERS,
    seed=SEED,
    pretrained=PRETRAINED_WEIGHTS,
    tiny_area=TINY_AREA,
    alpha_mode=ALPHA_MODE,
    alpha_temperature=ALPHA_TEMPERATURE,
    project=str((ROOT / "runs" / "detect" / DATASET_NAME).resolve()),
)
print("Trainer:", trainer)

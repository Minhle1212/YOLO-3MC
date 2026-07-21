# YOLO-3MC

A customized lightweight YOLO detector for **tiny UAV detection** on edge devices.

This repo contains the source code and model configurations for the paper
**"Lightweight YOLO Framework with High-Resolution Heads and
Distribution-Based Loss for Small UAV Detection"** (IAAA 2026).

> Paper: IAAA 2026 Proceedings, Track 3.A.1 — AI and Machine Learning for Aerial Systems I
> Authors: Hoang-Minh Le, Tuan-Duc Nguyen, Duc-Tho Mai
> Affiliations: FPT Swinburne University · Academy of Cryptography Techniques

---

## What is YOLO-3MC?

YOLO-3MC combines three synergistic modifications to a YOLOv11n backbone:

| Component | What it does |
|---|---|
| **P2 detection head** | Replaces the deep P5 (stride 32) with a stride-4 head that operates on a 160×160 grid — 4× the spatial density of the standard P3 head. |
| **NWD loss** | Models bounding boxes as 2D Gaussians and uses the Normalized Wasserstein Distance instead of CIoU. Gives stable gradients at sub-32-pixel scales where IoU collapses. |
| **Ghost convolutions** | Replaces standard convolutions in the backbone with cheap linear operations — ~46 % parameter reduction with no measurable accuracy drop. |

Result on the small-UAV benchmark: **57.21 % mAP@50-95 (+3.13 pp over YOLOv11n) at only 1.4 M parameters (46 % smaller)**.

The most important conceptual finding of the paper is **architecture-dataset co-design**: P2 + NWD is a *specialized* design that wins on tiny-target domains and loses on mixed-scale data. Edge detectors must be co-designed with the scale distribution of their target data, not scaled from a general baseline.

---

## Repo layout

```
.
├── configs/                      # Model architecture YAMLs
│   ├── yolo11n_ghost.yaml            # Ghost backbone only
│   ├── yolo11n_ghost_head.yaml       # Ghost + slim P2 head
│   ├── yolo11n_pcghost_head.yaml     # PC-Ghost + P2 head
│   ├── yolo11n_pcghost_hybrid.yaml
│   ├── yolo11n_pconv_ghost.yaml
│   └── yolo11n_uib_backbone.yaml     # UIB (MobileNetV4-style) backbone
│
├── core/                         # Custom modules registered with Ultralytics
│   ├── uib.py                       # Universal Inverted Bottleneck block
│   ├── gsconv.py                    # GSConv
│   ├── pconv_conv.py                # PConv variants
│   ├── pc_ghost.py                  # PC-Ghost block
│   ├── c3ghost_pcg.py               # C3-Ghost & C3-PCGhost
│   ├── slim_head.py                 # Lightweight detection head (P2)
│   ├── loss_nwd.py                  # Normalized Wasserstein Distance loss
│   ├── loss_ahl.py                  # AHL (Adaptive Hybrid Loss)
│   ├── trainer_nwd.py               # Custom trainer for NWD
│   └── trainer_ahl.py               # Custom trainer for AHL
│
├── train/
│   └── antiuavrgbt/
│       └── train_uib_ahl_rgbt.ipynb # Training notebook (UIB + AHL on Anti-UAV-RGBT)
│
├── framecut.py                   # Extract frames from Anti-UAV-RGBT videos
│
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# 1. Clone
git clone https://github.com/Minhle1212/YOLO-3MC.git
cd YOLO-3MC

# 2. Create a fresh environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install Ultralytics in editable / develop mode so the custom
#    modules in `core/` are registered via its plugin system
pip install -e .
# (If you are not packaging this repo, simply `pip install ultralytics`
#  works too — but you will need to manually register the modules.)
```

Tested with Python 3.10 and a single NVIDIA GPU (Ampere or newer, FP16).

---

## Data

The code expects data in YOLO format (one `.txt` per image with `class x y w h`,
normalized to `[0, 1]`). Two datasets were used in the paper:

| Dataset | Source | Notes |
|---|---|---|
| **Small UAV** | [Roboflow Universe — Sahu 2024](https://universe.roboflow.com) | 9 455 images, 75.6 % tiny instances — the target benchmark for P2 head + NWD |
| **Anti-UAV (visible)** | [Kaggle — Bulut 2025](https://www.kaggle.com) | 55 300 train images — used to show the architecture-dataset dependency |

The RGBT variant uses [Anti-UAV-RGBT](https://github.com/ZhaoJ9014/Anti-UAV-RGBT) (Zhao et al.).

> Datasets are **not** included in this repo (see `.gitignore`).
> Download them from the original sources and place them under `./datasets/`.

---

## Pretrained weights

| Model | Params | mAP@50-95 | Weights |
|---|---|---|---|
| YOLOv11n (baseline) | 2.6 M | 54.08 % | ultralytics release |
| YOLO-3MC (ours)     | 1.4 M | 57.21 % | HuggingFace (release pending) |

Pretrained weights are **not** tracked in this repo. See the HuggingFace model
card (link TBD) for downloads.

---

## Quickstart: train

```bash
# YOLO-3MC on Small UAV
yolo detect train \
    model=configs/yolo11n_pcghost_head.yaml \
    data=./datasets/small_uav/data.yaml \
    epochs=120 imgsz=640 batch=24 \
    optimizer=AdamW lr0=0.01 cos_lr=True \
    device=0 amp=True
```

Adjust `data=...` to point at your dataset config (a `.yaml` with `train`,
`val`, `test` paths and `nc:` for the number of classes).

## Quickstart: evaluate

```bash
yolo detect val \
    model=runs/detect/<run>/weights/best.pt \
    data=./datasets/small_uav/data.yaml \
    imgsz=640 device=0
```

## Quickstart: infer on a video / image

```bash
yolo detect predict \
    model=runs/detect/<run>/weights/best.pt \
    source=path/to/video.mp4 imgsz=640 conf=0.25
```

---

## Reproducing a training run

See `train/antiuavrgbt/train_uib_ahl_rgbt.ipynb` (and the sibling notebooks
`train_ghostnet_nwd_rgbt.ipynb`, `train_pcghost_ahl_rgbt.ipynb`,
`train_yolo11_rgbt.ipynb`) for the full training scripts used in the paper.

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{le2026yolo3mc,
  title     = {Lightweight {YOLO} Framework with High-Resolution Heads and
               Distribution-Based Loss for Small {UAV} Detection},
  author    = {Le, Hoang-Minh and Nguyen, Tuan-Duc and Mai, Duc-Tho},
  booktitle = {Proceedings of the 2nd International Conference on
               Intelligent Aerial Access and Applications (IAAA 2026)},
  year      = {2026},
  address   = {Ho Chi Minh City, Vietnam},
  track     = {3.A.1 — AI and Machine Learning for Aerial Systems I}
}
```

---

## License

Code in this repository is released under the MIT License (see `LICENSE`).
Datasets and pretrained weights are subject to their own licenses from
their original sources.

## Contact

Hoang-Minh Le · FPT Swinburne University · 104656973@student.swin.edu.au

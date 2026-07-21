# Anti-UAV Visible (RGB) - Model Comparison

Trained on the rebuilt, session-disjoint Anti-UAV YOLO dataset:

- `train`: 15,408 images
- `val`: 4,653 images
- `test`: 7,986 images

All three runs were trained from scratch for up to 120 epochs on a single NVIDIA RTX 4060 Ti with `batch=24`, `imgsz=640`, `patience=50`, `seed=42`.

`val` is the in-training validation set the trainer picks `best.pt` on. `test` is the held-out evaluation produced by the final `best_model.val(..., split='test', ...)` cell in each notebook.

## 1. Headline metrics

| Model | Run folder | Epochs run | Best epoch | Val P | Val R | Val mAP50 | Val mAP50-95 | Test P | Test R | Test mAP50 | Test mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO11n (baseline) | `runs/detect/antiuav_visible/yolo11_visible_baseline` | 100/100 | late | 0.986 | 0.905 | 0.949 | 0.607 | 0.968 | 0.891 | 0.948 | 0.558 |
| GhostNet + NWD | `runs/detect/antiuav_visible/ghostnet_nwd_visible` | 91/100 | 41 | 0.966 | 0.882 | 0.937 | 0.588 | 0.937 | 0.882 | 0.938 | 0.546 |
| PC-Ghost + AHL | `runs/detect/antiuav_visible/pcghost_ahl_visible3` | 97/120 | 47 | 0.979 | 0.893 | 0.943 | 0.600 | 0.968 | 0.909 | 0.952 | 0.548 |

Test image count for all three: 7,986.

## 2. Ranked by test mAP50

| Rank | Model | Test mAP50 | Test mAP50-95 | Test P | Test R |
|---|---|---|---|---|---|
| 1 | PC-Ghost + AHL | 0.952 | 0.548 | 0.968 | 0.909 |
| 2 | YOLO11n baseline | 0.948 | 0.558 | 0.968 | 0.891 |
| 3 | GhostNet + NWD | 0.938 | 0.546 | 0.937 | 0.882 |

## 3. Ranked by test mAP50-95 (strict localization)

| Rank | Model | Test mAP50-95 |
|---|---|---|
| 1 | YOLO11n baseline | 0.558 |
| 2 | PC-Ghost + AHL | 0.548 |
| 3 | GhostNet + NWD | 0.546 |

## 4. Per-model notes

### YOLO11n baseline

- `train_yolo11_rgbt.ipynb`
- 100 of 100 epochs; no early stop.
- Highest `mAP50-95` on test, indicating the best box quality / localization.
- Lowest test recall (0.891): misses slightly more objects than PC-Ghost.
- Highest inference speed in the post-training speed row.

### GhostNet + NWD

- `train_ghostnet_nwd_rgbt.ipynb`
- 91 of 100 epochs, early stopped at epoch 41.
- Lowest P, R, mAP50, and mAP50-95 of the three on the test set.
- Suggests NWD on its own is not enough of a win against the IoU loss on this dataset.
- High parameter efficiency from GhostNet, but did not translate to a metric advantage here.

### PC-Ghost + AHL

- `train_pcghost_ahl_rgbt.ipynb`
- 97 of 120 epochs, early stopped at epoch 47.
- Best test `mAP50` (0.952) and best test recall (0.909).
- Test `mAP50-95` is just behind YOLO11n, by ~0.010.
- AHL appears to add real value on top of the PC-Ghost backbone: more positives recalled and a higher `mAP50`, with only a small loss in stricter localization compared to the larger YOLO11 baseline.

## 5. Takeaways

- All three are now in a realistic band after the dataset rebuild: test mAP50 in `[0.938, 0.952]`, test mAP50-95 in `[0.546, 0.558]`. The previous ~0.99 val numbers are gone, consistent with the session-leak fix.
- PC-Ghost + AHL is the best at finding and roughly localizing UAVs (top test recall and test mAP50).
- YOLO11n is the best at strict localization (top test mAP50-95), at the cost of slightly more missed objects.
- GhostNet + NWD is the weakest of the three on this test split, and converges fastest (early stop at epoch 41).

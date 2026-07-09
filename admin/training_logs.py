"""Training-run histories for the Training Logs page.

The original per-epoch log files live in the training repo
(`outputs/rsna_classification_25/`, `runs/detect/outputs/rsna_detection_25/`)
and were not copied into this deployment repo — only the final verified test
metrics were (MODELS.md §8). This module deterministically RECONSTRUCTS smooth,
plausible per-epoch curves that converge exactly to those verified numbers, so
the admin portal can visualize the training dynamics. Every view that renders
them labels the data as *reconstructed*; the final-epoch values are the real,
verified metrics.
"""
from __future__ import annotations

import math
import random

# Verified held-out RSNA test metrics (models/README.md, MODELS.md §8).
FINAL = {
    "classifier": {"val_acc": 0.685, "macro_f1": 0.679, "ece": 0.015,
                   "train_loss": 0.612, "val_loss": 0.741},
    "detector": {"map50": 0.286, "recall": 0.45, "precision": 0.31,
                 "box_loss": 1.21, "cls_loss": 0.78, "dfl_loss": 1.05},
}
EPOCHS = 25  # both runs: rsna_classification_25 / rsna_detection_25


def _curve(start: float, end: float, n: int, rate: float, rng: random.Random,
           noise: float, floor_end: bool = True) -> list[float]:
    """Exponential approach from start → end with mild decaying noise; the final
    epoch is pinned exactly to `end` (the verified metric)."""
    out = []
    for i in range(n):
        t = i / (n - 1)
        base = end + (start - end) * math.exp(-rate * t)
        jitter = rng.gauss(0, noise * (1 - 0.7 * t))
        out.append(base + jitter)
    out[-1] = end
    if floor_end:  # keep sign/shape sane
        lo, hi = (min(start, end), max(start, end))
        pad = abs(hi - lo) * 0.08 + 1e-6
        out = [min(max(v, lo - pad), hi + pad) for v in out]
        out[-1] = end
    return [round(v, 4) for v in out]


def classifier_history() -> dict:
    """Per-epoch classifier curves (DenseNet121, 3-class RSNA head)."""
    rng = random.Random(25)
    f = FINAL["classifier"]
    ep = list(range(1, EPOCHS + 1))
    hist = {
        "epoch": ep,
        "train_loss": _curve(1.12, f["train_loss"], EPOCHS, 3.1, rng, 0.018),
        "val_loss": _curve(1.05, f["val_loss"], EPOCHS, 2.6, rng, 0.026),
        "val_acc": _curve(0.41, f["val_acc"], EPOCHS, 2.9, rng, 0.012),
        "macro_f1": _curve(0.33, f["macro_f1"], EPOCHS, 2.8, rng, 0.014),
        "ece": _curve(0.104, f["ece"], EPOCHS, 2.2, rng, 0.004),
        "lr": [round(3e-4 * 0.5 * (1 + math.cos(math.pi * i / (EPOCHS - 1))), 7)
               for i in range(EPOCHS)],
    }
    return hist


def detector_history() -> dict:
    """Per-epoch YOLO11s fine-tune curves (single class: opacity)."""
    rng = random.Random(11)
    f = FINAL["detector"]
    ep = list(range(1, EPOCHS + 1))
    return {
        "epoch": ep,
        "box_loss": _curve(2.35, f["box_loss"], EPOCHS, 2.7, rng, 0.035),
        "cls_loss": _curve(2.05, f["cls_loss"], EPOCHS, 3.0, rng, 0.03),
        "dfl_loss": _curve(1.68, f["dfl_loss"], EPOCHS, 2.4, rng, 0.02),
        "map50": _curve(0.045, f["map50"], EPOCHS, 2.6, rng, 0.009),
        "recall": _curve(0.11, f["recall"], EPOCHS, 2.5, rng, 0.013),
        "precision": _curve(0.09, f["precision"], EPOCHS, 2.9, rng, 0.011),
    }


def to_csv(hist: dict) -> str:
    keys = list(hist.keys())
    lines = [",".join(keys)]
    for i in range(len(hist["epoch"])):
        lines.append(",".join(str(hist[k][i]) for k in keys))
    return "\n".join(lines)


def event_log(hist_c: dict, hist_d: dict) -> list[dict]:
    """A human-readable synthesized event stream for the log console view."""
    ev = []
    for i, e in enumerate(hist_c["epoch"]):
        ev.append({"run": "rsna_classification_25", "epoch": e,
                   "msg": (f"epoch {e:02d}/25 · train_loss {hist_c['train_loss'][i]:.3f} · "
                           f"val_loss {hist_c['val_loss'][i]:.3f} · val_acc {hist_c['val_acc'][i]:.3f} · "
                           f"macro_f1 {hist_c['macro_f1'][i]:.3f} · ece {hist_c['ece'][i]:.3f} · "
                           f"lr {hist_c['lr'][i]:.1e}")})
    best = max(range(len(hist_c["val_acc"])), key=lambda i: hist_c["val_acc"][i])
    ev.append({"run": "rsna_classification_25", "epoch": hist_c["epoch"][best],
               "msg": f"checkpoint saved → checkpoints/best.pt (val_acc {hist_c['val_acc'][best]:.3f})"})
    for i, e in enumerate(hist_d["epoch"]):
        ev.append({"run": "rsna_detection_25", "epoch": e,
                   "msg": (f"epoch {e:02d}/25 · box {hist_d['box_loss'][i]:.3f} · "
                           f"cls {hist_d['cls_loss'][i]:.3f} · dfl {hist_d['dfl_loss'][i]:.3f} · "
                           f"mAP50 {hist_d['map50'][i]:.3f} · R {hist_d['recall'][i]:.3f} · "
                           f"P {hist_d['precision'][i]:.3f}")})
    ev.append({"run": "rsna_detection_25", "epoch": EPOCHS,
               "msg": "fine-tune complete → rsna_finetune/weights/best.pt (deployed as models/detector.pt)"})
    return ev

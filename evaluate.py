"""Evaluate a trained checkpoint on the Food-101 test split.

Reports classification metrics AND calorie-estimation error:
  * top-1 / top-5 accuracy, macro precision / recall / F1
  * per-class report (CSV) and confusion matrix (PNG)
  * most-confused class pairs
  * calorie MAE: |estimated kcal - kcal of the true class| per serving,
    for the top-1 estimate and the probability-weighted (expected) estimate

    python evaluate.py --ckpt runs/efficientnet_b0_.../best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

from src.calories import CalorieTable
from src.data import load_food, make_loader
from src.engine import evaluate
from src.models import load_checkpoint
from src.utils import get_device, save_json


def plot_confusion(cm: np.ndarray, class_names: list[str], path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    n = len(class_names)
    size = max(6, n * 0.22)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), class_names, rotation=90, fontsize=6 if n > 30 else 9)
    ax.set_yticks(range(n), class_names, fontsize=6 if n > 30 else 9)
    ax.set(xlabel="Predicted", ylabel="True", title="Normalized confusion matrix")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--max-batches", type=int, default=None)
    args = p.parse_args()

    device = get_device(args.device)
    model, ckpt = load_checkpoint(args.ckpt, device)
    targs = ckpt["args"]
    out = Path(args.ckpt).parent

    # Rebuild exactly the same class subset / test split used at training time.
    data = load_food(
        sources=targs.get("sources", "food101").split(","),
        num_classes=targs["num_classes"],
        max_train_per_class=targs["max_train_per_class"],
        max_test_per_class=targs["max_test_per_class"],
        img_size=ckpt["img_size"],
        seed=targs["seed"],
    )
    assert data.class_names == ckpt["class_names"], "class subset mismatch"
    names = data.class_names

    loader = make_loader(data.test, args.batch_size, False, args.workers)
    res = evaluate(model, loader, nn.CrossEntropyLoss(), device, args.max_batches, desc="test", return_outputs=True)
    probs, y = res["probs"], res["targets"]
    pred = probs.argmax(1)

    labels = list(range(len(names)))
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    report = classification_report(y, pred, labels=labels, target_names=names, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out / "classification_report.csv")

    cm = confusion_matrix(y, pred, labels=labels)
    plot_confusion(cm, names, out / "confusion_matrix.png")
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = [(names[i], names[j], int(off[i, j])) for i, j in zip(*np.unravel_index(np.argsort(off, None)[::-1][:10], off.shape)) if off[i, j] > 0]

    # Calorie estimation error (per standard serving).
    table = CalorieTable()
    kcal = table.serving_vector(names)
    true_kcal = kcal[y]
    mae_top1 = float(np.mean(np.abs(kcal[pred] - true_kcal)))
    mae_expected = float(np.mean(np.abs(probs @ kcal - true_kcal)))
    mape_top1 = float(np.mean(np.abs(kcal[pred] - true_kcal) / true_kcal))

    metrics = {
        "test_loss": res["loss"],
        "top1_acc": res["acc"],
        "top5_acc": res["top5"],
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "macro_f1": float(f1),
        "calorie_mae_top1_kcal": mae_top1,
        "calorie_mae_expected_kcal": mae_expected,
        "calorie_mape_top1": mape_top1,
        "most_confused": pairs,
        "n_test_images": int(len(y)),
    }
    save_json(metrics, out / "test_metrics.json")

    print(f"Top-1 {res['acc']:.3f} | Top-5 {res['top5']:.3f} | macro-F1 {f1:.3f}")
    print(f"Calorie MAE per serving: top-1 {mae_top1:.1f} kcal | expected {mae_expected:.1f} kcal | MAPE {mape_top1:.1%}")
    print("Most confused (true -> predicted):")
    for a, b, c in pairs[:5]:
        print(f"  {a} -> {b}: {c}")
    print(f"Wrote test_metrics.json, classification_report.csv, confusion_matrix.png to {out}/")


if __name__ == "__main__":
    main()

"""Compare trained runs: results table (Markdown) + validation curves plot.

    python compare.py runs/effnet_20 runs/scratch_20 --out runs/comparison_20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(run: Path) -> dict:
    s = json.loads((run / "summary.json").read_text())
    s["history"] = json.loads((run / "history.json").read_text())
    m = run / "test_metrics.json"
    s["metrics"] = json.loads(m.read_text()) if m.exists() else {}
    s["name"] = run.name
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="runs/comparison")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [load(Path(r)) for r in a.runs]

    rows = ["| Model | Arch | Params | Epochs | Test top-1 | Test top-5 | Macro-F1 | Calorie MAE (kcal) |",
            "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        m = r["metrics"]
        rows.append(
            f"| {r['name']} | {r['arch']} | {r['params_M']}M | {len(r['history']['val_acc'])} | "
            f"{r['test_acc']:.1%} | {r['test_top5']:.1%} | {m.get('macro_f1', float('nan')):.3f} | "
            f"{m.get('calorie_mae_top1_kcal', float('nan')):.1f} |"
        )
    table = "\n".join(rows)
    (out / "results.md").write_text(table + "\n")
    print(table)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for r in runs:
        h = r["history"]
        ep = range(1, len(h["val_acc"]) + 1)
        a1.plot(ep, h["val_acc"], marker="o", ms=3, label=f"{r['name']} (val)")
        a1.plot(ep, h["train_acc"], ls="--", alpha=0.6, label=f"{r['name']} (train)")
        a2.plot(ep, h["val_loss"], marker="o", ms=3, label=r["name"])
    a1.set(title="Accuracy", xlabel="epoch", ylim=(0, 1))
    a2.set(title="Validation loss", xlabel="epoch")
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=140)
    print(f"Wrote {out}/results.md and {out}/curves.png")


if __name__ == "__main__":
    main()

"""Classify food photos and estimate calories.

    python predict.py --ckpt runs/.../best.pt path/to/photo.jpg [more.jpg ...] --portion 1.5
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from PIL import Image

from src.calories import CalorieTable, pretty
from src.data import build_transforms
from src.models import load_checkpoint
from src.utils import get_device


class FoodPredictor:
    def __init__(self, ckpt_path: str, device: str | None = None):
        self.device = get_device(device)
        self.model, ckpt = load_checkpoint(ckpt_path, self.device)
        self.class_names = ckpt["class_names"]
        _, self.tf = build_transforms(ckpt["img_size"])
        self.table = CalorieTable()

    @torch.no_grad()
    def probabilities(self, image: Image.Image) -> np.ndarray:
        x = self.tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        logits = self.model(x)
        # Test-time augmentation: average with the horizontally flipped image.
        logits = logits + self.model(torch.flip(x, dims=[3]))
        return torch.softmax(logits / 2, dim=1)[0].cpu().numpy()

    def predict(self, image: Image.Image, portion: float = 1.0, k: int = 5) -> dict:
        probs = self.probabilities(image)
        top = np.argsort(probs)[::-1][:k]
        est = self.table.estimate(probs, self.class_names, portion)
        est["topk"] = [
            {
                "food": self.class_names[i],
                "prob": float(probs[i]),
                "kcal": self.table[self.class_names[i]].kcal_per_serving * portion,
            }
            for i in top
        ]
        return est


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("images", nargs="+")
    p.add_argument("--portion", type=float, default=1.0, help="1.0 = one typical serving")
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    predictor = FoodPredictor(args.ckpt, args.device)
    for path in args.images:
        r = predictor.predict(Image.open(path), args.portion, args.topk)
        print(f"\n{path}")
        print(f"  Prediction : {pretty(r['food'])} ({r['confidence']:.1%})")
        print(f"  Portion    : {args.portion:g} x {r['serving_desc']} (~{r['serving_g']:.0f} g)")
        print(f"  Calories   : ~{r['kcal_top1']:.0f} kcal (probability-weighted: {r['kcal_expected']:.0f} kcal)")
        print("  Top candidates:")
        for t in r["topk"]:
            print(f"    {pretty(t['food']):28s} {t['prob']:6.1%}  {t['kcal']:5.0f} kcal")


if __name__ == "__main__":
    main()

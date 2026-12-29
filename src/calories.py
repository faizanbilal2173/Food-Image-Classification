"""Calorie lookup and estimation.

The classifier predicts *what* the food is; calories come from a per-class
nutrition table (data/calories.csv) holding approximate reference values
(kcal per 100 g and a typical serving size). Two estimates are offered:

* top-1 estimate: calories of the most likely class.
* expected estimate: probability-weighted average over all classes,
  E[kcal] = sum_c p(c | image) * kcal(c). This hedges when the model is unsure
  between, say, a light salad and a heavy pasta.

Both are scaled by a portion multiplier (1.0 = one typical serving).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_TABLE = Path(__file__).resolve().parent.parent / "data" / "calories.csv"


@dataclass(frozen=True)
class FoodInfo:
    food: str
    kcal_per_100g: float
    serving_g: float
    serving_desc: str

    @property
    def kcal_per_serving(self) -> float:
        return self.kcal_per_100g * self.serving_g / 100.0


class CalorieTable:
    def __init__(self, path: str | Path = DEFAULT_TABLE):
        self.items: dict[str, FoodInfo] = {}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                self.items[row["food"]] = FoodInfo(
                    food=row["food"],
                    kcal_per_100g=float(row["kcal_per_100g"]),
                    serving_g=float(row["serving_g"]),
                    serving_desc=row["serving_desc"],
                )

    def __getitem__(self, food: str) -> FoodInfo:
        return self.items[food]

    def __contains__(self, food: str) -> bool:
        return food in self.items

    def serving_vector(self, class_names: list[str]) -> np.ndarray:
        """kcal per serving for each class, in model output order."""
        missing = [c for c in class_names if c not in self.items]
        if missing:
            raise KeyError(f"No calorie entry for: {missing}")
        return np.array([self.items[c].kcal_per_serving for c in class_names], dtype=np.float64)

    def estimate(self, probs: np.ndarray, class_names: list[str], portion: float = 1.0) -> dict:
        """Calorie estimate from a probability vector over `class_names`."""
        kcal = self.serving_vector(class_names)
        top = int(np.argmax(probs))
        info = self.items[class_names[top]]
        return {
            "food": info.food,
            "confidence": float(probs[top]),
            "serving_desc": info.serving_desc,
            "serving_g": info.serving_g * portion,
            "kcal_top1": float(kcal[top] * portion),
            "kcal_expected": float(np.dot(probs, kcal) * portion),
        }


def pretty(name: str) -> str:
    return name.replace("_", " ").title()

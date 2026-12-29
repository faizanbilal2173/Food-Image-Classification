"""Web app backend: serves the frontend (web/) and a prediction API.

    python server.py                    # http://127.0.0.1:8000
    python server.py --host 0.0.0.0     # reachable from a phone on the same Wi-Fi

API
  GET  /api/models               trained models found in runs/*/best.pt
  POST /api/predict              multipart: image=<file>, portion=<float>, model=<run name>
"""
from __future__ import annotations

import argparse
import io
import json
from functools import lru_cache
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from predict import FoodPredictor
from src.calories import pretty

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
WEB = ROOT / "web"

app = FastAPI(title="Food Calorie Estimator")


def list_models() -> list[dict]:
    out = []
    for ckpt in sorted(RUNS.glob("*/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
        if ckpt.parent.name == "smoke" or not (ckpt.parent / "summary.json").exists():
            continue  # skip the debug run and models still training
        summary_path = ckpt.parent / "summary.json"
        s = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        out.append({
            "name": ckpt.parent.name,
            "arch": s.get("arch"),
            "num_classes": s.get("num_classes"),
            "test_acc": s.get("test_acc"),
        })
    return out


def default_model() -> str:
    models = list_models()
    if not models:
        raise HTTPException(503, "No trained model found in runs/. Train one first.")
    # Prefer the model that knows the most dishes, then the most accurate.
    return max(models, key=lambda m: ((m["num_classes"] or 0), (m["test_acc"] or 0)))["name"]


@lru_cache(maxsize=4)
def get_predictor(name: str) -> FoodPredictor:
    ckpt = RUNS / name / "best.pt"
    if not ckpt.exists():
        raise HTTPException(404, f"Unknown model {name!r}")
    return FoodPredictor(str(ckpt))


@app.get("/api/models")
def models():
    return {"models": list_models(), "default": default_model() if list_models() else None}


@app.post("/api/predict")
async def predict(image: UploadFile = File(...), portion: float = Form(1.0), model: str | None = Form(None)):
    if not 0.1 <= portion <= 5:
        raise HTTPException(400, "portion must be between 0.1 and 5")
    raw = await image.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(413, "Image too large (max 15 MB)")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "Could not read that file as an image")

    name = model or default_model()
    p = get_predictor(name)
    r = p.predict(img, portion, k=5)
    return {
        "model": name,
        "food": r["food"],
        "label": pretty(r["food"]),
        "confidence": r["confidence"],
        "serving_desc": r["serving_desc"],
        "serving_g": r["serving_g"],
        "kcal": r["kcal_top1"],
        "kcal_expected": r["kcal_expected"],
        "kcal_per_100g": p.table[r["food"]].kcal_per_100g,
        "topk": [{**t, "label": pretty(t["food"])} for t in r["topk"]],
        "num_classes": len(p.class_names),
    }


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port)

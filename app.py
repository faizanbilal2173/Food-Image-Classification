"""Web demo: upload a food photo -> predicted dish + calorie estimate.

    python app.py                       # uses the newest runs/*/best.pt
    python app.py --ckpt runs/.../best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr

from predict import FoodPredictor
from src.calories import pretty


def latest_checkpoint() -> str:
    ckpts = sorted(Path("runs").glob("*/best.pt"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        raise SystemExit("No checkpoint found in runs/. Train a model first (see README).")
    return str(ckpts[-1])


def build_ui(predictor: FoodPredictor) -> gr.Blocks:
    def run(image, portion):
        if image is None:
            return {}, "Upload a photo to get started."
        r = predictor.predict(image, portion, k=5)
        labels = {pretty(t["food"]): t["prob"] for t in r["topk"]}
        rows = "\n".join(f"| {pretty(t['food'])} | {t['prob']:.1%} | {t['kcal']:.0f} |" for t in r["topk"])
        md = (
            f"## {pretty(r['food'])}  \n"
            f"**Estimated calories:** ~{r['kcal_top1']:.0f} kcal  \n"
            f"Portion: {portion:g} × {r['serving_desc']} (~{r['serving_g']:.0f} g)  \n"
            f"Probability-weighted estimate: {r['kcal_expected']:.0f} kcal\n\n"
            f"| Candidate | Probability | kcal |\n|---|---|---|\n{rows}\n\n"
            "<sub>Calories are approximate reference values for a typical serving; "
            "real values depend on recipe and portion size.</sub>"
        )
        return labels, md

    with gr.Blocks(title="Food Classifier & Calorie Estimator") as demo:
        gr.Markdown(f"# Food Classifier & Calorie Estimator\nCNN trained on Food-101 · {len(predictor.class_names)} classes")
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="pil", label="Food photo")
                portion = gr.Slider(0.25, 3.0, value=1.0, step=0.25, label="Portion (× typical serving)")
                btn = gr.Button("Analyze", variant="primary")
            with gr.Column():
                label = gr.Label(num_top_classes=5, label="Top predictions")
                info = gr.Markdown()
        btn.click(run, [img, portion], [label, info])
        img.change(run, [img, portion], [label, info])
        portion.release(run, [img, portion], [label, info])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--share", action="store_true", help="create a temporary public Gradio link")
    a = ap.parse_args()
    ckpt = a.ckpt or latest_checkpoint()
    print(f"Loading {ckpt}")
    build_ui(FoodPredictor(ckpt)).launch(share=a.share)

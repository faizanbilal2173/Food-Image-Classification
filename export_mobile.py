"""Export a trained checkpoint for offline, on-device inference in the Flutter app.

Produces in mobile/assets/:
  model.onnx   the CNN (float32, or int8 with --int8)
  foods.json   class names in output order + calorie info for each dish

and prints a comparison of PyTorch vs ONNX float32 vs ONNX int8 on test images
(accuracy, agreement, size, CPU latency) for the report.

    python export_mobile.py --ckpt runs/effnet_pk/best.pt --int8
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from src.calories import CalorieTable, pretty
from src.data import load_food
from src.models import load_checkpoint

ASSETS = Path(__file__).resolve().parent / "mobile" / "assets"


def export_onnx(model, img_size: int, path: Path):
    dummy = torch.randn(1, 3, img_size, img_size)
    kwargs = dict(input_names=["input"], output_names=["logits"], opset_version=18,
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    try:
        torch.onnx.export(model, (dummy,), str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, (dummy,), str(path), **kwargs)
    import onnx

    m = onnx.load(str(path), load_external_data=True)  # fold any external-data file into one
    onnx.save_model(m, str(path), save_as_external_data=False)
    onnx.checker.check_model(str(path))


def quantize_int8(fp32: Path, out: Path, calib: np.ndarray):
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"input": calib[i : i + 1]} for i in range(len(calib))])

        def get_next(self):
            return next(self.it, None)

    pre = out.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32), str(pre))
    quantize_static(str(pre), str(out), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    pre.unlink()


def batches(ds, n, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(n, len(ds)), replace=False)
    xs, ys = zip(*(ds[int(i)] for i in idx))
    return torch.stack(xs).numpy(), np.array(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--int8", action="store_true", help="ship the int8 model (else float32)")
    ap.add_argument("--n-test", type=int, default=1500, help="test images for the comparison")
    ap.add_argument("--n-calib", type=int, default=300, help="calibration images for int8")
    ap.add_argument("--work", default="runs/mobile_export")
    a = ap.parse_args()

    import onnxruntime as ort

    model, ckpt = load_checkpoint(a.ckpt, "cpu")
    names, size, targs = ckpt["class_names"], ckpt["img_size"], ckpt["args"]
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)

    fp32, int8 = work / "model_fp32.onnx", work / "model_int8.onnx"
    export_onnx(model, size, fp32)

    data = load_food(sources=targs.get("sources", "food101").split(","), num_classes=targs["num_classes"],
                     max_train_per_class=targs["max_train_per_class"], max_test_per_class=targs["max_test_per_class"],
                     img_size=size, seed=targs["seed"])
    assert data.class_names == names
    calib, _ = batches(data.val, a.n_calib, seed=1)
    quantize_int8(fp32, int8, calib)

    x, y = batches(data.test, a.n_test)
    with torch.no_grad():
        ref = torch.cat([model(torch.from_numpy(x[i : i + 64])) for i in range(0, len(x), 64)]).numpy()

    rows = [("PyTorch float32", None, ref)]
    for label, path in (("ONNX float32", fp32), ("ONNX int8", int8)):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        out = np.concatenate([sess.run(None, {"input": x[i : i + 1]})[0] for i in range(len(x))])
        t0 = time.perf_counter()
        for i in range(50):
            sess.run(None, {"input": x[i : i + 1]})
        rows.append((label, path, out, (time.perf_counter() - t0) / 50 * 1000))

    print(f"\n{len(x)} test images, {len(names)} classes")
    print(f"{'model':16s} {'size':>8s} {'top-1':>7s} {'agree w/ PyTorch':>17s} {'CPU ms':>7s}")
    for r in rows:
        label, path, out = r[:3]
        acc = (out.argmax(1) == y).mean()
        agree = (out.argmax(1) == ref.argmax(1)).mean()
        sz = f"{path.stat().st_size / 1e6:.1f}MB" if path else f"{sum(p.numel() for p in model.parameters()) * 4 / 1e6:.1f}MB"
        ms = f"{r[3]:.1f}" if len(r) > 3 else "-"
        print(f"{label:16s} {sz:>8s} {acc:7.3f} {agree:17.3f} {ms:>7s}")

    ASSETS.mkdir(parents=True, exist_ok=True)
    chosen = int8 if a.int8 else fp32
    shutil.copy(chosen, ASSETS / "model.onnx")
    table = CalorieTable()
    foods = {
        "model": Path(a.ckpt).parent.name,
        "precision": "int8" if a.int8 else "float32",
        "img_size": size,
        "resize": int(size * 1.14),
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "classes": [
            {"food": n, "label": pretty(n), "kcal_per_100g": table[n].kcal_per_100g,
             "serving_g": table[n].serving_g, "serving_desc": table[n].serving_desc}
            for n in names
        ],
    }
    (ASSETS / "foods.json").write_text(json.dumps(foods, indent=1))
    print(f"\nWrote {ASSETS/'model.onnx'} ({chosen.stat().st_size/1e6:.1f} MB, {foods['precision']}) and foods.json")


if __name__ == "__main__":
    main()

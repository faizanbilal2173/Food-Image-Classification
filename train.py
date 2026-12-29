"""Train a CNN on Food-101.

Examples
--------
Quick subset run (minutes on an M-series Mac):
    python train.py --arch efficientnet_b0 --num-classes 20 --max-train-per-class 200 --epochs 8

From-scratch baseline on the same subset:
    python train.py --arch scratch --num-classes 20 --max-train-per-class 200 --epochs 30

Food-101 + Pakistani/Indian dishes (+ your own photos in data/custom/):
    python train.py --arch efficientnet_b0 --sources food101,desi,custom --max-train-per-class 250 --epochs 8
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.data import SOURCES, load_food, make_loader
from src.engine import evaluate, train_one_epoch
from src.models import ARCHS, build_model, count_parameters, head_parameters, set_backbone_trainable
from src.utils import get_device, plot_history, save_json, seed_everything


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", choices=ARCHS, default="efficientnet_b0")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3, help="peak LR (head / scratch model)")
    p.add_argument("--backbone-lr-mult", type=float, default=0.1, help="backbone LR = lr * mult (transfer only)")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--freeze-epochs", type=int, default=1, help="epochs to train only the head (transfer only)")
    p.add_argument("--patience", type=int, default=5, help="early stopping patience (epochs)")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--sources", default="food101", help=f"comma list of {list(SOURCES)}")
    p.add_argument("--num-classes", type=int, default=None, help="use a random subset of K classes")
    p.add_argument("--max-train-per-class", type=int, default=None)
    p.add_argument("--max-test-per-class", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None, help="cuda | mps | cpu (auto by default)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None, help="output dir (default runs/<arch>_<timestamp>)")
    p.add_argument("--balance", action="store_true", help="sqrt-balanced class sampling for imbalanced data")
    p.add_argument("--max-batches", type=int, default=None, help="debug: limit batches per epoch")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args.device)
    out = Path(args.out or f"runs/{args.arch}_{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)

    data = load_food(
        sources=args.sources.split(","),
        num_classes=args.num_classes,
        max_train_per_class=args.max_train_per_class,
        max_test_per_class=args.max_test_per_class,
        img_size=args.img_size,
        seed=args.seed,
    )
    n_cls = len(data.class_names)
    print(f"Device: {device} | classes: {n_cls} | train {len(data.train)} | val {len(data.val)} | test {len(data.test)}")

    train_loader = make_loader(data.train, args.batch_size, True, args.workers, balance=args.balance)
    val_loader = make_loader(data.val, args.batch_size, False, args.workers)
    test_loader = make_loader(data.test, args.batch_size, False, args.workers)

    model = build_model(args.arch, n_cls).to(device)
    total, _ = count_parameters(model)
    print(f"Model: {args.arch} | parameters: {total / 1e6:.2f}M")

    # Two LR groups for transfer learning: new head learns fast, pretrained backbone slowly.
    if args.arch == "scratch":
        groups = [{"params": model.parameters(), "lr": args.lr}]
        max_lrs = [args.lr]
    else:
        head_ids = {id(p) for p in head_parameters(model, args.arch)}
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        head = [p for p in model.parameters() if id(p) in head_ids]
        bb_lr = args.lr * args.backbone_lr_mult
        groups = [{"params": backbone, "lr": bb_lr}, {"params": head, "lr": args.lr}]
        max_lrs = [bb_lr, args.lr]

    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    steps_per_epoch = min(len(train_loader), args.max_batches or len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lrs, epochs=args.epochs, steps_per_epoch=steps_per_epoch, pct_start=0.15
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "val_top5")}
    best_acc, bad_epochs = -1.0, 0
    ckpt_path = out / "best.pt"

    for epoch in range(1, args.epochs + 1):
        frozen = args.arch != "scratch" and epoch <= args.freeze_epochs
        set_backbone_trainable(model, args.arch, not frozen)
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, args.max_batches, desc=f"epoch {epoch}"
        )
        val = evaluate(model, val_loader, criterion, device, args.max_batches, desc="val")
        for k, v in zip(history, (tr_loss, tr_acc, val["loss"], val["acc"], val["top5"])):
            history[k].append(v)
        print(
            f"Epoch {epoch:02d}/{args.epochs} {'[head only] ' if frozen else ''}"
            f"train loss {tr_loss:.3f} acc {tr_acc:.3f} | val loss {val['loss']:.3f} "
            f"acc {val['acc']:.3f} top5 {val['top5']:.3f} | {time.time() - t0:.0f}s"
        )

        if val["acc"] > best_acc:
            best_acc, bad_epochs = val["acc"], 0
            torch.save(
                {
                    "arch": args.arch,
                    "model_state": model.state_dict(),
                    "class_names": data.class_names,
                    "img_size": args.img_size,
                    "epoch": epoch,
                    "val_acc": best_acc,
                    "args": vars(args),
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping: no val improvement for {args.patience} epochs.")
                break

    save_json(history, out / "history.json")
    plot_history(history, out / "training_curves.png")

    # Final test-set score with the best checkpoint.
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state"])
    test = evaluate(model, test_loader, criterion, device, args.max_batches, desc="test")
    summary = {"arch": args.arch, "best_val_acc": best_acc, "test_acc": test["acc"], "test_top5": test["top5"],
               "num_classes": n_cls, "params_M": round(total / 1e6, 2)}
    save_json(summary, out / "summary.json")
    print(f"Test top-1 {test['acc']:.3f} | top-5 {test['top5']:.3f}")
    print(f"Saved checkpoint, curves and summary to {out}/")


if __name__ == "__main__":
    main()

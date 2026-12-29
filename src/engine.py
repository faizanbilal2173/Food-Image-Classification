"""Training / evaluation loops."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .utils import topk_correct


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, max_batches=None, desc="train"):
    model.train()
    loss_sum, correct, n = 0.0, 0, 0
    bar = tqdm(loader, desc=desc, leave=False)
    for step, (x, y) in enumerate(bar):
        if max_batches and step >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        loss_sum += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
        bar.set_postfix(loss=f"{loss_sum / n:.3f}", acc=f"{correct / n:.3f}")
    return loss_sum / max(n, 1), correct / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, max_batches=None, desc="eval", return_outputs=False):
    model.eval()
    loss_sum, top1, top5, n = 0.0, 0, 0, 0
    all_probs, all_targets = [], []
    for step, (x, y) in enumerate(tqdm(loader, desc=desc, leave=False)):
        if max_batches and step >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += criterion(logits, y).item() * y.size(0)
        c1, c5 = topk_correct(logits, y, ks=(1, 5))
        top1 += c1
        top5 += c5
        n += y.size(0)
        if return_outputs:
            all_probs.append(torch.softmax(logits, 1).cpu().numpy())
            all_targets.append(y.cpu().numpy())
    out = {"loss": loss_sum / max(n, 1), "acc": top1 / max(n, 1), "top5": top5 / max(n, 1)}
    if return_outputs:
        out["probs"] = np.concatenate(all_probs)
        out["targets"] = np.concatenate(all_targets)
    return out

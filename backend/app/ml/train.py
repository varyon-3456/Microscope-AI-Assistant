"""Entrena el U-Net con datos sintéticos del gemelo digital (sin necesidad de etiquetar).

Uso (desde backend/):
    pip install -r requirements-ml.txt
    python -m app.ml.train --steps 600 --batch 8
Genera weights/unet_synth.pt que el backend usará cuando method="unet".
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from .. import config
from ..services.simulator import simulate_cells, simulate_particles
from .unet import UNet


def make_batch(batch: int, size: int, rng: np.random.Generator, device):
    xs, ys = [], []
    for _ in range(batch):
        seed = int(rng.integers(0, 10_000_000))
        sim = simulate_particles(size, seed, n=int(rng.integers(40, 120)), anomalies=False) if rng.random() < 0.6 \
            else simulate_cells(size, seed, n=int(rng.integers(20, 60)), anomalies=False)
        img = sim.image
        if sim.kind == "cells":           # normaliza polaridad: objetos oscuros -> brillantes
            img = 1.0 - img
        img = (img - img.min()) / max(img.max() - img.min(), 1e-6)
        if rng.random() < 0.5:
            img, m = img[:, ::-1], sim.mask[:, ::-1]
        else:
            m = sim.mask
        xs.append(np.ascontiguousarray(img)[None])
        ys.append(np.ascontiguousarray(m)[None])
    x = torch.from_numpy(np.stack(xs)).float().to(device)
    y = torch.from_numpy(np.stack(ys)).float().to(device)
    return x, y


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        x, y = make_batch(a.batch, a.size, rng, device)
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 25 == 0 or step == 1:
            with torch.no_grad():
                iou = ((torch.sigmoid(logits) > 0.5) & (y > 0.5)).sum() / (((torch.sigmoid(logits) > 0.5) | (y > 0.5)).sum() + 1e-6)
            print(f"step {step:4d}/{a.steps}  loss {loss.item():.4f}  IoU {iou.item():.3f}  {time.time() - t0:.0f}s", flush=True)
    config.WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), config.WEIGHTS_PATH)
    print("Pesos guardados en", config.WEIGHTS_PATH)


if __name__ == "__main__":
    main()

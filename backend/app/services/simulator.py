"""Gemelo digital simplificado: genera imágenes sintéticas de microscopía con
verdad de terreno (máscara + anomalías inyectadas). Sirve para demos, tests y
para entrenar el U-Net sin datos reales."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

KINDS = ("nanoparticles", "cells", "lattice")


@dataclass
class SimResult:
    image: np.ndarray                 # float32 [0,1]
    mask: np.ndarray                  # uint8 {0,1} verdad de terreno de objetos
    nm_per_px: float
    kind: str
    injected: list = field(default_factory=list)  # anomalías inyectadas


def _bg_gradient(h, w, rng, amp=0.12):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a, b = rng.uniform(-1, 1, 2)
    g = (a * xx / w + b * yy / h)
    g = (g - g.min()) / max(g.max() - g.min(), 1e-6)
    return amp * g


def _noise(img, rng, gain=60.0, read=0.02):
    img = np.clip(img, 0, 1)
    out = rng.poisson(img * gain).astype(np.float32) / gain
    out += rng.normal(0, read, img.shape).astype(np.float32)
    return out


def simulate_particles(size=768, seed=0, n=90, anomalies=True) -> SimResult:
    rng = np.random.default_rng(seed)
    h = w = size
    img = np.full((h, w), 0.12, np.float32) + _bg_gradient(h, w, rng)
    mask = np.zeros((h, w), np.uint8)
    injected = []
    placed = []
    attempts = 0
    while len(placed) < n and attempts < n * 30:
        attempts += 1
        r = float(np.clip(rng.normal(14, 3.5), 6, 28))
        x, y = rng.uniform(r + 4, w - r - 4), rng.uniform(r + 4, h - r - 4)
        if any((x - px) ** 2 + (y - py) ** 2 < (r + pr + 3) ** 2 for px, py, pr in placed):
            continue
        placed.append((x, y, r))
        ar = rng.uniform(0.85, 1.0)
        ang = rng.uniform(0, 180)
        inten = rng.uniform(0.55, 0.8)
        layer = np.zeros((h, w), np.float32)
        cv2.ellipse(layer, (int(x), int(y)), (int(r), max(2, int(r * ar))), ang, 0, 360, 1.0, -1)
        cv2.ellipse(mask, (int(x), int(y)), (int(r), max(2, int(r * ar))), ang, 0, 360, 1, -1)
        shade = cv2.GaussianBlur(layer, (0, 0), r * 0.35)
        img += inten * np.maximum(layer * 0.7, shade)
    if anomalies:
        # 1) aglomerado grande
        ax, ay, ar_ = int(w * 0.72), int(h * 0.25), 46
        layer = np.zeros((h, w), np.float32)
        cv2.circle(layer, (ax, ay), ar_, 1.0, -1)
        cv2.circle(mask, (ax, ay), ar_, 1, -1)
        img += 0.6 * cv2.GaussianBlur(layer, (0, 0), 5)
        injected.append({"type": "agglomerate", "x": ax, "y": ay, "r": ar_})
        # 2) arañazo lineal
        sx, sy, ex, ey = int(w * 0.1), int(h * 0.8), int(w * 0.45), int(h * 0.62)
        line = np.zeros((h, w), np.float32)
        cv2.line(line, (sx, sy), (ex, ey), 1.0, 3)
        img += 0.7 * cv2.GaussianBlur(line, (0, 0), 1.2)
        injected.append({"type": "scratch", "x": (sx + ex) // 2, "y": (sy + ey) // 2})
        # 3) región desenfocada
        x0, y0, x1, y1 = int(w * 0.04), int(h * 0.04), int(w * 0.34), int(h * 0.34)
        img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), 12)
        injected.append({"type": "defocus", "x": (x0 + x1) // 2, "y": (y0 + y1) // 2})
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    img = _noise(img, rng)
    return SimResult(np.clip(img, 0, 1), mask, 4.0, "nanoparticles", injected)


def simulate_cells(size=768, seed=0, n=45, anomalies=True) -> SimResult:
    rng = np.random.default_rng(seed)
    h = w = size
    img = np.full((h, w), 0.55, np.float32) + _bg_gradient(h, w, rng, 0.08)
    mask = np.zeros((h, w), np.uint8)
    placed = []
    attempts = 0
    while len(placed) < n and attempts < n * 40:
        attempts += 1
        rx = rng.uniform(16, 30)
        ry = rx * rng.uniform(0.6, 1.0)
        x, y = rng.uniform(rx + 5, w - rx - 5), rng.uniform(ry + 5, h - ry - 5)
        if any((x - px) ** 2 + (y - py) ** 2 < (max(rx, ry) + pr + 4) ** 2 for px, py, pr in placed):
            continue
        placed.append((x, y, max(rx, ry)))
        ang = rng.uniform(0, 180)
        body = np.zeros((h, w), np.float32)
        cv2.ellipse(body, (int(x), int(y)), (int(rx), int(ry)), ang, 0, 360, 1.0, -1)
        cv2.ellipse(mask, (int(x), int(y)), (int(rx), int(ry)), ang, 0, 360, 1, -1)
        img -= 0.22 * cv2.GaussianBlur(body, (0, 0), 1.5)
        nuc = np.zeros((h, w), np.float32)
        cv2.ellipse(nuc, (int(x + rng.normal(0, 2)), int(y + rng.normal(0, 2))),
                    (int(rx * 0.45), int(ry * 0.45)), ang, 0, 360, 1.0, -1)
        img -= 0.18 * cv2.GaussianBlur(nuc, (0, 0), 2)
    injected = []
    if anomalies:
        bx, by = int(w * 0.8), int(h * 0.75)
        blob = np.zeros((h, w), np.float32)
        cv2.circle(blob, (bx, by), 30, 1.0, -1)
        img += 0.35 * cv2.GaussianBlur(blob, (0, 0), 6)
        injected.append({"type": "debris", "x": bx, "y": by})
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    img = _noise(img, rng, gain=80, read=0.015)
    return SimResult(np.clip(img, 0, 1), mask, 500.0, "cells", injected)


def simulate_lattice(size=768, seed=0, anomalies=True) -> SimResult:
    """Red atómica hexagonal con dos granos, vacantes y un defecto ('imagen STEM')."""
    rng = np.random.default_rng(seed)
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = 14.0  # espaciado en px

    def hex_pattern(theta):
        c, s = np.cos(theta), np.sin(theta)
        xr, yr = c * xx - s * yy, s * xx + c * yy
        v = np.zeros_like(xx)
        for k in range(3):
            ang = k * np.pi / 3
            kx, ky = np.cos(ang), np.sin(ang)
            v += np.cos(2 * np.pi / (a * np.sqrt(3) / 2) * (kx * xr + ky * yr))
        return v / 3.0

    g1 = hex_pattern(0.0)
    g2 = hex_pattern(np.deg2rad(18))
    boundary = 1 / (1 + np.exp(np.clip(-(xx - w * 0.6 + 0.15 * (yy - h / 2)) / 3.0, -50, 50)))
    pat = g1 * (1 - boundary) + g2 * boundary
    img = np.exp(1.8 * pat)
    img = (img - img.min()) / (img.max() - img.min())
    injected = []
    if anomalies:
        for _ in range(7):  # vacantes
            vx, vy = rng.integers(40, w - 40), rng.integers(40, h - 40)
            g = np.exp(-(((xx - vx) ** 2 + (yy - vy) ** 2) / (2 * 5.0 ** 2)))
            img = img * (1 - 0.9 * g)
            injected.append({"type": "vacancy", "x": int(vx), "y": int(vy)})
        cx, cy = int(w * 0.25), int(h * 0.7)  # impureza brillante
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 14.0 ** 2)))
        img = np.clip(img + 0.9 * g, 0, 1.4)
        injected.append({"type": "impurity", "x": cx, "y": cy})
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.9)
    img = _noise(img / 1.4, rng, gain=50, read=0.03)
    return SimResult(np.clip(img, 0, 1), np.zeros((h, w), np.uint8), 0.02, "lattice", injected)


def simulate(kind="nanoparticles", size=768, seed=0, anomalies=True) -> SimResult:
    if kind == "cells":
        return simulate_cells(size, seed, anomalies=anomalies)
    if kind == "lattice":
        return simulate_lattice(size, seed, anomalies=anomalies)
    return simulate_particles(size, seed, anomalies=anomalies)

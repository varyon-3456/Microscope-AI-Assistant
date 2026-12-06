"""Análisis en frecuencia: FFT, detección de periodicidad (redes cristalinas)."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import peak_local_max


def analyze_fft(gray: np.ndarray, nm_per_px: float | None = None, lang: str = "es") -> tuple[dict, np.ndarray]:
    h, w = gray.shape
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    crop = gray[y0:y0 + s, x0:x0 + s].astype(np.float32)
    crop = crop - crop.mean()
    win = np.outer(np.hanning(s), np.hanning(s)).astype(np.float32)
    F = np.fft.fftshift(np.fft.fft2(crop * win))
    mag = np.abs(F)
    logm = np.log1p(mag)
    c = s // 2
    yy, xx = np.ogrid[:s, :s]
    r = np.hypot(yy - c, xx - c)
    rmin = max(6, s // 80)
    ring = (r > rmin) & (r < s * 0.45)
    vals = logm[ring]
    thr = float(vals.mean() + 5.0 * vals.std())
    work = np.where(ring, logm, 0)
    pts = peak_local_max(work, min_distance=max(4, s // 60), threshold_abs=thr, num_peaks=24)

    total_power = float((mag[ring] ** 2).sum()) + 1e-9
    peaks = []
    for (py, px) in pts:
        ky, kx = (py - c) / s, (px - c) / s       # ciclos/píxel
        f = float(np.hypot(kx, ky))
        if f <= 0:
            continue
        d_px = 1.0 / f
        ang = float(np.degrees(np.arctan2(-ky, kx)) % 180)
        pw = float(mag[max(0, py - 2):py + 3, max(0, px - 2):px + 3].__pow__(2).sum()) / total_power
        peaks.append({"x": int(px), "y": int(py), "d_px": round(d_px, 2),
                      "d_nm": round(d_px * nm_per_px, 4) if nm_per_px else None,
                      "angle": round(ang, 1), "power": round(pw, 5)})
    peaks.sort(key=lambda p: -p["power"])
    power_in_peaks = float(sum(p["power"] for p in peaks))
    periodic = len(peaks) >= 4 and power_in_peaks > 0.02
    lattice = None
    if periodic:
        angs = sorted({round(p["angle"] / 5) * 5 % 180 for p in peaks[:12]})
        n = len(angs)
        lattice = "hexagonal" if n >= 3 else ("square/rectangular" if n == 2 else "linear")
        if n == 2 and abs(((angs[1] - angs[0]) % 180) - 90) > 15:
            lattice = "oblique"
    dom = [p["d_px"] for p in peaks[:6]]
    out = {
        "periodic": bool(periodic),
        "lattice": lattice,
        "n_peaks": len(peaks),
        "power_in_peaks": round(power_in_peaks, 4),
        "dominant_spacing_px": round(float(np.median(dom)), 2) if dom else None,
        "dominant_spacing_nm": round(float(np.median(dom)) * nm_per_px, 4) if (dom and nm_per_px) else None,
        "peaks": peaks[:12],
    }
    lo, hi = np.percentile(logm, (50, 99.8))
    img = np.clip((logm - lo) / max(hi - lo, 1e-6), 0, 1)
    img8 = cv2.applyColorMap((img * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    for p in peaks[:12]:
        cv2.circle(img8, (p["x"], p["y"]), 9, (255, 255, 0), 1, cv2.LINE_AA)
    return out, img8

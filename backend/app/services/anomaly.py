"""Detección de anomalías en dos niveles:
1) Objeto: puntuaciones robustas (mediana/MAD) sobre rasgos morfológicos.
2) Región: mapa de anomalía por parches (estadísticos locales + z-score robusto),
   sin necesidad de datos etiquetados (enfoque no supervisado)."""
from __future__ import annotations

import cv2
import numpy as np

FEATURES = [
    ("area_px", "area", "área"),
    ("circularity", "circularity", "circularidad"),
    ("solidity", "solidity", "solidez"),
    ("aspect_ratio", "aspect ratio", "relación de aspecto"),
    ("mean_intensity", "intensity", "intensidad"),
]


def _robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    if mad < 1e-9:
        mad = x.std() + 1e-9
    return (x - med) / mad


def score_objects(objs: list, threshold: float = 3.5, lang: str = "es") -> list:
    if len(objs) < 8:
        return objs
    zs = {}
    for key, _, _ in FEATURES:
        v = np.array([o[key] for o in objs], np.float64)
        if key == "area_px":
            v = np.log(v + 1)
        zs[key] = _robust_z(v)
    for i, o in enumerate(objs):
        best, reasons = 0.0, []
        for key, en, es in FEATURES:
            z = float(zs[key][i])
            if abs(z) > best:
                best = abs(z)
            if abs(z) >= threshold:
                label = es if lang == "es" else en
                if lang == "es":
                    direction = "alto" if z > 0 else "bajo"
                    reasons.append(f"{label} {direction} ({z:+.1f}σ)")
                else:
                    direction = "high" if z > 0 else "low"
                    reasons.append(f"{label} {direction} ({z:+.1f}σ)")
        o["anomaly_score"] = round(best, 2)
        o["is_anomaly"] = bool(best >= threshold and len(reasons) > 0)
        o["reasons"] = reasons
    return objs


def _local_features(gray: np.ndarray, win: int) -> list:
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    k = (win, win)
    mean = cv2.blur(g, k)
    std = np.sqrt(np.maximum(cv2.blur(g * g, k) - mean ** 2, 0))
    lap = cv2.Laplacian(g, cv2.CV_32F)
    lap_e = np.sqrt(cv2.blur(lap * lap, k))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.blur(np.hypot(gx, gy), k)
    ker = np.ones((win, win), np.uint8)
    return [mean, std, lap_e, grad, cv2.dilate(g, ker), cv2.erode(g, ker)]


def anomaly_map(gray: np.ndarray, sensitivity: float = 1.0, lang: str = "es"):
    """Mapa de anomalía no supervisado estilo PatchCore-lite: cada parche se describe
    con estadísticos locales y se puntúa por su distancia a los k vecinos más
    parecidos *de la misma imagen*. Lo habitual (muchos parches parecidos) puntúa
    bajo; lo único/raro (contaminación, aglomerados, impurezas) puntúa alto."""
    from scipy.spatial import cKDTree

    h, w = gray.shape
    win = int(max(25, min(h, w) // 14) | 1)
    feats = _local_features(gray, win)
    step = max(4, win // 3)
    gh, gw = max(8, h // step), max(8, w // step)
    grid = np.stack([cv2.resize(f, (gw, gh), interpolation=cv2.INTER_AREA) for f in feats], axis=-1)
    flat = grid.reshape(-1, grid.shape[-1])
    X = (flat - flat.mean(0)) / (flat.std(0) + 1e-6)
    k = int(min(max(3, len(X) * 0.02), len(X) - 1))
    d, _ = cKDTree(X).query(X, k=k + 1)
    sc = d[:, 1:].mean(1)
    med = np.median(sc)
    mad = np.median(np.abs(sc - med)) * 1.4826 + 1e-6
    z = ((sc - med) / mad).reshape(gh, gw).astype(np.float32)
    zmap = cv2.resize(z, (w, h), interpolation=cv2.INTER_CUBIC)
    zmap = cv2.GaussianBlur(zmap, (0, 0), step / 2)
    thr = 6.0 / max(sensitivity, 0.2)
    norm = np.clip(np.log1p(np.maximum(zmap - thr * 0.5, 0)) / np.log1p(30.0), 0, 1)
    amap = zmap

    regions = []
    mask = (amap > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    gsm = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    glob_mean, glob_std = float(gsm.mean()), float(gsm.std()) + 1e-6
    lap_all = cv2.Laplacian(gsm, cv2.CV_32F)
    glob_lap = float(np.abs(lap_all).mean()) + 1e-6
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < (win * win) * 0.3:
            continue
        sel = lab == i
        score = float(amap[sel].max())
        reg_mean = float(gsm[sel].mean())
        reg_lap = float(np.abs(lap_all[sel]).mean())
        elong = max(bw, bh) / max(1.0, min(bw, bh))
        if elong > 4.0 and area < 0.05 * h * w:
            kind = "linear_artifact"
        elif reg_lap < 0.55 * glob_lap:
            kind = "defocus"
        elif (reg_mean - glob_mean) / glob_std > 1.2:
            kind = "bright_anomaly"
        elif (reg_mean - glob_mean) / glob_std < -1.2:
            kind = "dark_anomaly"
        else:
            kind = "texture_anomaly"
        regions.append({
            "id": len(regions) + 1,
            "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
            "cx": round(float(cent[i][0]), 1), "cy": round(float(cent[i][1]), 1),
            "area_px": int(area), "score": round(score, 2), "kind": kind,
        })
    regions.sort(key=lambda r: -r["score"])
    regions = regions[:12]
    for j, r in enumerate(regions, 1):
        r["id"] = j
    return norm.astype(np.float32), regions

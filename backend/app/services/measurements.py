"""Medición morfológica por objeto y estadísticas globales."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import regionprops

MAX_POLY_OBJECTS = 2500


def _polygon(region, max_pts=60):
    minr, minc, maxr, maxc = region.bbox
    m = np.pad(region.image.astype(np.uint8), 1)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    c = max(cnts, key=cv2.contourArea)
    eps = 0.6
    ap = cv2.approxPolyDP(c, eps, True)
    while len(ap) > max_pts:
        eps *= 1.5
        ap = cv2.approxPolyDP(c, eps, True)
    return [[round(float(x) - 1 + minc, 1), round(float(y) - 1 + minr, 1)] for x, y in ap[:, 0, :]]


def measure_objects(labels: np.ndarray, gray: np.ndarray, nm_per_px: float | None):
    s = nm_per_px if nm_per_px else 1.0
    objs = []
    for i, r in enumerate(regionprops(labels, intensity_image=gray)):
        per = max(r.perimeter, 1e-6)
        circ = float(min(1.0, 4 * np.pi * r.area / per ** 2))
        minor = max(r.axis_minor_length, 1e-6)
        o = {
            "id": int(r.label),
            "area_px": int(r.area),
            "area": float(r.area * s * s),
            "eq_diameter": float(r.equivalent_diameter_area * s),
            "perimeter": float(per * s),
            "circularity": round(circ, 4),
            "eccentricity": round(float(r.eccentricity), 4),
            "solidity": round(float(r.solidity), 4),
            "aspect_ratio": round(float(r.axis_major_length / minor), 4),
            "mean_intensity": round(float(r.intensity_mean), 4),
            "cx": round(float(r.centroid[1]), 1),
            "cy": round(float(r.centroid[0]), 1),
            "bbox": [int(r.bbox[1]), int(r.bbox[0]), int(r.bbox[3]), int(r.bbox[2])],
            "anomaly_score": 0.0,
            "is_anomaly": False,
            "reasons": [],
            "polygon": _polygon(r) if i < MAX_POLY_OBJECTS else [],
        }
        objs.append(o)
    return objs


def _hist(values, bins=18):
    if len(values) == 0:
        return {"edges": [], "counts": []}
    counts, edges = np.histogram(values, bins=min(bins, max(5, len(values) // 3)))
    return {"edges": [round(float(e), 3) for e in edges], "counts": [int(c) for c in counts]}


def summarize(objs, labels: np.ndarray, nm_per_px: float | None):
    h, w = labels.shape
    unit = "nm" if nm_per_px else "px"
    if not objs:
        return {"count": 0, "unit": unit, "coverage": 0.0, "histogram": _hist([])}
    d = np.array([o["eq_diameter"] for o in objs])
    circ = np.array([o["circularity"] for o in objs])
    summ = {
        "count": len(objs),
        "unit": unit,
        "coverage": round(float((labels > 0).mean()), 4),
        "diameter_mean": float(d.mean()),
        "diameter_median": float(np.median(d)),
        "diameter_std": float(d.std()),
        "diameter_min": float(d.min()),
        "diameter_max": float(d.max()),
        "pdi": round(float(d.std() / max(d.mean(), 1e-9)), 4),
        "circularity_mean": round(float(circ.mean()), 4),
        "aspect_ratio_mean": round(float(np.mean([o["aspect_ratio"] for o in objs])), 4),
        "density_per_um2": None,
        "histogram": _hist(d),
    }
    if nm_per_px:
        area_um2 = (h * w) * (nm_per_px ** 2) / 1e6
        summ["density_per_um2"] = round(len(objs) / max(area_um2, 1e-9), 4)
    if len(objs) >= 5:
        pts = np.array([[o["cx"], o["cy"]] for o in objs])
        dd, _ = cKDTree(pts).query(pts, k=2)
        nn = dd[:, 1]
        expected = 0.5 / np.sqrt(len(objs) / (h * w))
        summ["clark_evans"] = round(float(nn.mean() / expected), 3)  # <1 agrupado, ~1 aleatorio, >1 regular
        summ["nn_distance_mean"] = float(nn.mean() * (nm_per_px or 1.0))
    return summ

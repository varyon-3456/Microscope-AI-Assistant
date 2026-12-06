"""Orquestador: imagen -> segmentación -> medidas -> anomalías -> calidad -> FFT -> insights."""
from __future__ import annotations

import time

import cv2
import numpy as np
from skimage.segmentation import find_boundaries

from . import anomaly, copilot, fft_analysis, measurements, quality
from .imageio_utils import LoadedImage, to_u8
from .segmentation import SegParams, segment


def _palette(n: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    hsv = np.zeros((max(n, 1) + 1, 1, 3), np.uint8)
    hsv[:, 0, 0] = (rng.permutation(180))[: n + 1] if n < 180 else rng.integers(0, 180, n + 1)
    hsv[:, 0, 1] = 200
    hsv[:, 0, 2] = 255
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[:, 0, :]
    bgr[0] = 0
    return bgr


def render_images(gray, labels, objs, amap, regions, fft_img):
    u8 = to_u8(gray)
    h, w = u8.shape
    base = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)

    # RGBA segmentación (relleno semitransparente por instancia)
    pal = _palette(int(labels.max()))
    seg = np.zeros((h, w, 4), np.uint8)
    fg = labels > 0
    seg[fg, :3] = pal[labels[fg]]
    seg[fg, 3] = 120
    bnd = find_boundaries(labels, mode="inner")
    seg[bnd, :3] = (255, 255, 255)
    seg[bnd, 3] = 230

    # RGBA mapa de calor de anomalía
    heat8 = (np.clip(amap, 0, 1) * 255).astype(np.uint8)
    col = cv2.applyColorMap(heat8, cv2.COLORMAP_TURBO)
    heat = np.dstack([col, (np.clip(amap, 0, 1) ** 0.8 * 190).astype(np.uint8)])

    # Composición opaca (informes / visión de Claude)
    comp = base.copy().astype(np.float32)
    a = heat[..., 3:4].astype(np.float32) / 255.0
    comp = comp * (1 - a) + heat[..., :3].astype(np.float32) * a
    comp = comp.astype(np.uint8)
    comp[bnd] = (255, 220, 0)
    anomalous_ids = {o["id"] for o in objs if o["is_anomaly"]}
    if anomalous_ids:
        am = np.isin(labels, list(anomalous_ids))
        edge = find_boundaries(np.where(am, labels, 0), mode="outer")
        comp[edge] = (60, 60, 255)
    for r in regions:
        x0, y0, x1, y1 = r["bbox"]
        cv2.rectangle(comp, (x0, y0), (x1, y1), (255, 0, 255), 2)
        cv2.putText(comp, f"#{r['id']}", (x0 + 3, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)
    return {
        "original": u8,
        "segmentation": seg,
        "anomaly": heat,
        "overlay": comp,
        "fft": fft_img,
    }


def suggest_next_rois(regions, w, h, nm_per_px, top=3):
    """Paso hacia microscopía autónoma: propone dónde volver a adquirir (ROI + zoom)
    priorizando las regiones más anómalas / inciertas."""
    rois = []
    for r in regions[:top]:
        x0, y0, x1, y1 = r["bbox"]
        bw, bh = x1 - x0, y1 - y0
        pad = 0.35 * max(bw, bh)
        rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
        rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
        zoom = max(2.0, min(20.0, 0.8 * min(w / max(rx1 - rx0, 1), h / max(ry1 - ry0, 1))))
        rois.append({
            "region_id": r["id"], "kind": r["kind"], "priority": r["score"],
            "bbox": [round(rx0), round(ry0), round(rx1), round(ry1)],
            "center": [round(r["cx"]), round(r["cy"])],
            "suggested_zoom": round(float(zoom), 1),
            "fov_nm": round(float((rx1 - rx0) * nm_per_px), 1) if nm_per_px else None,
        })
    return rois


def run(loaded: LoadedImage, seg_params: SegParams, nm_per_px: float | None = None,
        anomaly_sensitivity: float = 1.0, anomaly_threshold: float = 3.5, lang: str = "es"):
    t0 = time.time()
    gray = loaded.gray
    eff_nm = (nm_per_px / loaded.scale_factor) if nm_per_px else None  # px procesado -> nm
    labels, seg_info = segment(gray, seg_params)
    objs = measurements.measure_objects(labels, gray, eff_nm)
    anomaly.score_objects(objs, anomaly_threshold, lang)
    summary = measurements.summarize(objs, labels, eff_nm)
    amap, regions = anomaly.anomaly_map(gray, anomaly_sensitivity, lang)
    qual = quality.assess_quality(gray, loaded.raw_u8, lang)
    fft_res, fft_img = fft_analysis.analyze_fft(gray, eff_nm, lang)
    images = render_images(gray, labels, objs, amap, regions, fft_img)

    h, w = gray.shape
    data = {
        "width": w, "height": h,
        "original_shape": list(loaded.original_shape),
        "scale_factor": loaded.scale_factor,
        "bit_depth": loaded.bit_depth,
        "nm_per_px": eff_nm,
        "calibrated": bool(nm_per_px),
        "segmentation": seg_info,
        "summary": summary,
        "objects": objs,
        "anomaly_regions": regions,
        "anomaly_summary": {
            "n_objects": int(sum(o["is_anomaly"] for o in objs)),
            "n_regions": len(regions),
            "anomalous_area_fraction": round(float((amap > 0.3).mean()), 4),
        },
        "quality": qual,
        "fft": fft_res,
        "params": {**seg_params.to_dict(), "nm_per_px": nm_per_px,
                   "anomaly_sensitivity": anomaly_sensitivity, "anomaly_threshold": anomaly_threshold},
        "elapsed_s": round(time.time() - t0, 2),
    }
    data["autonomy"] = {"next_rois": suggest_next_rois(regions, w, h, eff_nm)}
    data["insights"] = copilot.local_insights(data, lang)
    return data, images

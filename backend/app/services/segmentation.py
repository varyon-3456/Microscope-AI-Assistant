"""Segmentación de estructuras: pipeline clásico (CLAHE + umbral + watershed) y
opcionalmente U-Net (PyTorch) si hay pesos disponibles."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

from .imageio_utils import to_u8


@dataclass
class SegParams:
    method: str = "classical"          # classical | unet
    threshold: str = "otsu"            # otsu | adaptive | triangle
    polarity: str = "auto"             # auto | bright | dark
    min_area: int = 40                 # px
    smooth: float = 1.2                # sigma gaussiana
    split_touching: bool = True        # watershed
    split_sensitivity: float = 0.25    # h-maxima relativo (menor = más divisiones)
    flatten_background: bool = True

    @classmethod
    def from_dict(cls, d: dict | None):
        d = d or {}
        base = cls()
        for k, v in d.items():
            if hasattr(base, k) and v is not None:
                setattr(base, k, type(getattr(base, k))(v))
        return base

    def to_dict(self):
        return asdict(self)


def _flatten(gray: np.ndarray) -> np.ndarray:
    k = max(31, (min(gray.shape) // 6) | 1)
    bg = cv2.GaussianBlur(gray, (0, 0), k / 3)
    out = gray - bg + float(bg.mean())
    return np.clip(out, 0, 1).astype(np.float32)


def preprocess(gray: np.ndarray, p: SegParams) -> np.ndarray:
    g = gray.copy()
    if p.flatten_background:
        g = _flatten(g)
    if p.smooth > 0:
        g = cv2.GaussianBlur(g, (0, 0), p.smooth)
    u8 = to_u8(g)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(u8)


def _binary(u8: np.ndarray, p: SegParams) -> np.ndarray:
    if p.threshold == "adaptive":
        bs = max(31, (min(u8.shape) // 12) | 1)
        fg = cv2.adaptiveThreshold(u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, bs, -6) > 0
    elif p.threshold == "triangle":
        _, th = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
        fg = th > 0
    else:
        _, th = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg = th > 0
    if p.threshold != "adaptive":
        if p.polarity == "dark" or (p.polarity == "auto" and fg.mean() > 0.5):
            fg = ~fg
    elif p.polarity == "dark":
        fg = cv2.adaptiveThreshold(u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, max(31, (min(u8.shape) // 12) | 1), -6) > 0
    return fg


def _clean(fg: np.ndarray, min_area: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab].astype(np.uint8)


def split_objects(mask: np.ndarray, sensitivity: float) -> np.ndarray:
    """Separa objetos en contacto: watershed sobre transformada de distancia con
    marcadores h-maxima (robusto frente a sobre-segmentación de formas alargadas)."""
    dist = ndi.distance_transform_edt(mask)
    dist_s = cv2.GaussianBlur(dist.astype(np.float32), (0, 0), 1.5)
    vals = dist_s[mask > 0]
    if vals.size == 0:
        return np.zeros(mask.shape, np.int32)
    h = max(0.8, float(sensitivity) * float(np.percentile(vals, 90)))
    markers, n = ndi.label(h_maxima(dist_s, h))
    if n == 0:
        return cv2.connectedComponents(mask, connectivity=8)[1].astype(np.int32)
    return watershed(-dist_s, markers, mask=mask.astype(bool)).astype(np.int32)


def relabel(lab: np.ndarray, min_area: int) -> np.ndarray:
    out = np.zeros_like(lab, np.int32)
    nxt = 1
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    for i, c in zip(ids, counts):
        if c >= min_area:
            out[lab == i] = nxt
            nxt += 1
    return out


def segment(gray: np.ndarray, p: SegParams) -> tuple[np.ndarray, dict]:
    """Devuelve (labels int32, info)."""
    info = {"method": p.method, "engine": "classical"}
    if p.method == "unet":
        try:
            from ..ml.infer import predict_prob, weights_available
            if weights_available():
                # el modelo se entrenó con objetos brillantes: normaliza polaridad
                fg0 = _binary(preprocess(gray, p), p)
                inp = gray
                if fg0.any() and (~fg0).any() and gray[fg0].mean() < gray[~fg0].mean():
                    inp = 1.0 - gray
                inp = (inp - inp.min()) / max(float(inp.max() - inp.min()), 1e-6)
                prob = predict_prob(inp.astype(np.float32))
                fg = prob > 0.5
                info["engine"] = "unet"
                mask = _clean(fg, p.min_area)
                lab = split_objects(mask, p.split_sensitivity) if p.split_touching else \
                    cv2.connectedComponents(mask, connectivity=8)[1].astype(np.int32)
                return relabel(lab, p.min_area), info
            info["fallback"] = "no_weights"
        except Exception as exc:  # torch ausente, etc.
            info["fallback"] = f"unet_unavailable: {type(exc).__name__}"
    u8 = preprocess(gray, p)
    fg = _binary(u8, p)
    mask = _clean(fg, p.min_area)
    if p.split_touching:
        lab = split_objects(mask, p.split_sensitivity)
    else:
        lab = cv2.connectedComponents(mask, connectivity=8)[1].astype(np.int32)
    return relabel(lab, p.min_area), info

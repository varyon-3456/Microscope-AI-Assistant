"""Control de calidad de imagen: foco, ruido, contraste, saturación, iluminación."""
from __future__ import annotations

import cv2
import numpy as np


def estimate_noise(gray: np.ndarray) -> float:
    """Método de Immerkaer (rápido, sin referencia). Entrada [0,1] -> sigma [0,1]."""
    h, w = gray.shape
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), -1, k)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(conv).sum() / (6.0 * (w - 2) * (h - 2)))


def assess_quality(gray: np.ndarray, raw_u8: np.ndarray | None = None, lang: str = "es") -> dict:
    g = gray.astype(np.float32)
    sm = cv2.GaussianBlur(g, (0, 0), 1.2)
    lap_var = float(cv2.Laplacian(sm, cv2.CV_32F).var())
    # nitidez de bordes: gradiente fuerte (p99) relativo al contraste global
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    q1, q99 = np.percentile(sm, (1, 99))
    edge_ratio = float(np.percentile(np.hypot(gx, gy), 99) / max(q99 - q1, 1e-6))
    focus_score = float(np.clip(100 * edge_ratio / 0.12, 0, 100))
    noise = estimate_noise(g)
    p1, p99 = np.percentile(g, (1, 99))
    contrast = float(p99 - p1)
    snr = float((g.mean()) / max(noise, 1e-6))
    snr_db = float(20 * np.log10(max(snr, 1e-6)))
    sat = 0.0
    if raw_u8 is not None:
        sat = float(((raw_u8 <= 1) | (raw_u8 >= 254)).mean())
    big = cv2.GaussianBlur(g, (0, 0), max(g.shape) / 6)
    illum = float(big.std() / max(g.mean(), 1e-6))

    warnings = []
    T = (lambda es, en: es if lang == "es" else en)
    if focus_score < 45:
        warnings.append({"level": "warn", "code": "blur", "text": T(
            "La imagen parece desenfocada o con poca nitidez.", "The image looks out of focus or low in sharpness.")})
    if noise > 0.06:
        warnings.append({"level": "warn", "code": "noise", "text": T(
            "Nivel de ruido alto; considera promediar fotogramas o aumentar el tiempo de adquisición.",
            "High noise level; consider frame averaging or longer dwell time.")})
    if contrast < 0.25:
        warnings.append({"level": "warn", "code": "contrast", "text": T(
            "Contraste bajo: el rango dinámico utilizado es reducido.", "Low contrast: reduced dynamic range in use.")})
    if sat > 0.02:
        warnings.append({"level": "alert", "code": "saturation", "text": T(
            f"{sat*100:.1f}% de píxeles saturados; se pierde información.", f"{sat*100:.1f}% saturated pixels; information is lost.")})
    if illum > 0.18:
        warnings.append({"level": "info", "code": "illumination", "text": T(
            "Iluminación/fondo no uniforme (se corrige en el análisis).", "Non-uniform illumination/background (corrected during analysis).")})

    score = 100.0
    score -= max(0, 50 - focus_score) * 0.8
    score -= min(30, max(0, noise - 0.03) * 400)
    score -= max(0, 0.35 - contrast) * 60
    score -= min(20, sat * 600)
    return {
        "score": round(float(np.clip(score, 0, 100)), 1),
        "focus_score": round(focus_score, 1),
        "laplacian_var": round(lap_var, 6),
        "noise_sigma": round(noise, 5),
        "snr_db": round(snr_db, 1),
        "contrast": round(contrast, 3),
        "saturation": round(sat, 4),
        "illumination_nonuniformity": round(illum, 3),
        "warnings": warnings,
    }

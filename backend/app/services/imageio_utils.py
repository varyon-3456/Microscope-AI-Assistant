"""Carga y normalización de imágenes de microscopía (PNG/JPG/TIF 8-16 bits)."""
from __future__ import annotations

import io
import os
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

MAX_SIDE_DEFAULT = int(os.getenv("MAX_SIDE", "2048"))


@dataclass
class LoadedImage:
    gray: np.ndarray          # float32 [0,1], ya normalizada por percentiles
    raw_u8: np.ndarray        # uint8 aproximación de la imagen cruda (para saturación)
    scale_factor: float       # <1 si se redujo el tamaño
    original_shape: tuple     # (h, w) originales
    bit_depth: int


def _to_gray(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3:
        # tif multipágina/stack (z,y,x) o RGB (y,x,c)
        if arr.shape[-1] in (3, 4):
            arr = arr[..., :3].astype(np.float32).mean(axis=-1)
        else:
            arr = arr[0]
    return arr


def load_image(data: bytes, filename: str = "", max_side: int = MAX_SIDE_DEFAULT) -> LoadedImage:
    name = (filename or "").lower()
    arr = None
    if name.endswith((".tif", ".tiff")):
        try:
            import tifffile
            arr = tifffile.imread(io.BytesIO(data))
        except Exception:
            arr = None
    if arr is None:
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            if im.mode in ("I;16", "I;16B", "I;16L", "I"):
                arr = np.array(im)
            else:
                arr = np.array(im.convert("RGB")) if im.mode not in ("L",) else np.array(im)
        except Exception:
            buf = np.frombuffer(data, np.uint8)
            arr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise ValueError("No se pudo leer la imagen (formato no soportado).")
    arr = _to_gray(np.asarray(arr))
    bit_depth = 16 if arr.dtype == np.uint16 else 8
    arr = arr.astype(np.float32)
    h0, w0 = arr.shape[:2]

    lo, hi = np.percentile(arr, (0.5, 99.5))
    if hi - lo < 1e-6:
        lo, hi = float(arr.min()), float(arr.max()) + 1e-6
    norm = np.clip((arr - lo) / (hi - lo), 0, 1).astype(np.float32)
    amin, amax = float(arr.min()), float(arr.max())
    raw_u8 = ((arr - amin) / max(amax - amin, 1e-6) * 255).astype(np.uint8)

    scale = 1.0
    longest = max(h0, w0)
    if longest > max_side:
        scale = max_side / longest
        new_size = (int(round(w0 * scale)), int(round(h0 * scale)))
        norm = cv2.resize(norm, new_size, interpolation=cv2.INTER_AREA)
        raw_u8 = cv2.resize(raw_u8, new_size, interpolation=cv2.INTER_AREA)
    return LoadedImage(norm, raw_u8, scale, (h0, w0), bit_depth)


def to_u8(gray: np.ndarray) -> np.ndarray:
    return np.clip(gray * 255.0, 0, 255).astype(np.uint8)


def encode_png(img: np.ndarray) -> bytes:
    """img: uint8 gray / BGR / BGRA -> PNG bytes."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("No se pudo codificar PNG")
    return buf.tobytes()


def encode_jpeg(img: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("No se pudo codificar JPEG")
    return buf.tobytes()


def decode_gray_png16(data: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    return (arr.astype(np.float32) / 65535.0)

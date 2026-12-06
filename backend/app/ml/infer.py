"""Inferencia U-Net (carga perezosa, por teselas, con relleno reflect)."""
from __future__ import annotations

import numpy as np

from .. import config

_model = None


def weights_available() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return config.WEIGHTS_PATH.exists()


def _get_model():
    global _model
    if _model is None:
        import torch
        from .unet import UNet
        m = UNet()
        state = torch.load(config.WEIGHTS_PATH, map_location="cpu")
        m.load_state_dict(state)
        m.eval()
        _model = m
    return _model


def predict_prob(gray: np.ndarray, tile: int = 512, overlap: int = 32) -> np.ndarray:
    """gray float32 [0,1] -> probabilidad float32 del mismo tamaño."""
    import torch
    model = _get_model()
    h, w = gray.shape
    ph, pw = (-h) % 8, (-w) % 8
    padded = np.pad(gray, ((overlap, overlap + ph), (overlap, overlap + pw)), mode="reflect")
    out = np.zeros_like(padded, np.float32)
    cnt = np.zeros_like(padded, np.float32)
    H, W = padded.shape
    step = tile - 2 * overlap
    with torch.no_grad():
        for y in range(0, H - 2 * overlap, step):
            for x in range(0, W - 2 * overlap, step):
                y1, x1 = min(y + tile, H), min(x + tile, W)
                y0, x0 = max(0, y1 - tile), max(0, x1 - tile)
                patch = padded[y0:y1, x0:x1]
                ph_, pw_ = (-patch.shape[0]) % 8, (-patch.shape[1]) % 8
                pp = np.pad(patch, ((0, ph_), (0, pw_)), mode="reflect")
                t = torch.from_numpy(pp)[None, None].float()
                pr = torch.sigmoid(model(t))[0, 0].numpy()[: patch.shape[0], : patch.shape[1]]
                out[y0:y1, x0:x1] += pr
                cnt[y0:y1, x0:x1] += 1
    prob = out / np.maximum(cnt, 1)
    return prob[overlap:overlap + h, overlap:overlap + w].astype(np.float32)

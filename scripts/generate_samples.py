"""Genera imágenes de ejemplo (PNG y TIFF 16 bits) con el gemelo digital."""
import sys
from pathlib import Path

import numpy as np
import cv2
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.services.simulator import simulate  # noqa: E402

out = ROOT / "samples"
out.mkdir(exist_ok=True)
for kind, seed in [("nanoparticles", 11), ("cells", 12), ("lattice", 13)]:
    sim = simulate(kind, size=1024, seed=seed)
    cv2.imwrite(str(out / f"sample_{kind}.png"), (sim.image * 255).astype(np.uint8))
    print("->", out / f"sample_{kind}.png", f"(nm/px sugerido: {sim.nm_per_px})")
tifffile.imwrite(out / "sample_nanoparticles_16bit.tif", (simulate("nanoparticles", size=1024, seed=21).image * 65535).astype(np.uint16))
print("-> sample_nanoparticles_16bit.tif")

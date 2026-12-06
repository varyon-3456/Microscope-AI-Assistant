"""Analiza una imagen SIN servidor ni interfaz.   Todo editable en Python.

  python analyze.py samples/sample_nanoparticles.png --nm 4
  python analyze.py mi_imagen.tif --nm 0.8 --polarity dark --min-area 80
  python analyze.py --demo lattice            (gemelo digital: nanoparticles | cells | lattice)

Guarda en resultados/<nombre>/: original/overlay/segmentation/anomaly/fft .png,
objects.csv, data.json y report.html
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))

from app.services import pipeline, report, simulator  # noqa: E402
from app.services.imageio_utils import encode_png, load_image  # noqa: E402
from app.services.segmentation import SegParams  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", help="ruta de la imagen (png/jpg/tif)")
    ap.add_argument("--demo", choices=simulator.KINDS, help="usa una imagen simulada")
    ap.add_argument("--nm", type=float, default=None, help="escala nm/píxel")
    ap.add_argument("--method", default="classical", choices=["classical", "unet"])
    ap.add_argument("--threshold", default="otsu", choices=["otsu", "adaptive", "triangle"])
    ap.add_argument("--polarity", default="auto", choices=["auto", "bright", "dark"])
    ap.add_argument("--min-area", type=int, default=40)
    ap.add_argument("--split-sensitivity", type=float, default=0.25)
    ap.add_argument("--anomaly-sensitivity", type=float, default=1.0)
    ap.add_argument("--lang", default="es", choices=["es", "en"])
    ap.add_argument("--out", default="resultados")
    a = ap.parse_args()

    if a.demo:
        sim = simulator.simulate(a.demo, seed=1)
        data_bytes, name, nm = encode_png((sim.image * 255).astype(np.uint8)), f"demo_{a.demo}", a.nm or sim.nm_per_px
    elif a.image:
        p = Path(a.image)
        data_bytes, name, nm = p.read_bytes(), p.stem, a.nm
    else:
        ap.error("indica una imagen o usa --demo")

    loaded = load_image(data_bytes, a.image or "demo.png")
    params = SegParams(method=a.method, threshold=a.threshold, polarity=a.polarity,
                       min_area=a.min_area, split_sensitivity=a.split_sensitivity)
    data, images = pipeline.run(loaded, params, nm, anomaly_sensitivity=a.anomaly_sensitivity, lang=a.lang)

    out = ROOT / a.out / name
    out.mkdir(parents=True, exist_ok=True)
    for k, img in images.items():
        (out / f"{k}.png").write_bytes(encode_png(img))
    data.update(id=name, filename=name)
    (out / "data.json").write_text(json.dumps(data, default=float), encoding="utf-8")
    with open(out / "objects.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "eq_diameter", "circularity", "solidity", "aspect_ratio", "mean_intensity", "cx", "cy", "anomaly_score", "reasons"])
        for o in data["objects"]:
            w.writerow([o["id"], round(o["eq_diameter"], 4), o["circularity"], o["solidity"], o["aspect_ratio"],
                        o["mean_intensity"], o["cx"], o["cy"], o["anomaly_score"], " | ".join(o["reasons"])])
    (out / "report.html").write_text(report.build_html(name, data, data, out, a.lang), encoding="utf-8")

    s, q = data["summary"], data["quality"]
    print(f"\n== {name} ==  {data['width']}x{data['height']} px, unidad: {s['unit']}")
    print(f"Objetos: {s['count']} | diámetro medio: {s.get('diameter_mean', 0):.2f} {s['unit']} | PDI: {s.get('pdi')}")
    print(f"Anomalías: {data['anomaly_summary']['n_objects']} objetos, {data['anomaly_summary']['n_regions']} regiones | Calidad: {q['score']}/100")
    for i in data["insights"]:
        print(f" [{i['level']:5}] {i['title']}: {i['text']}")
    print(f"\nResultados en: {out}")


if __name__ == "__main__":
    main()

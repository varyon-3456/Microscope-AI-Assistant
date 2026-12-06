"""Tests del motor de análisis (sin necesidad de levantar el servidor).
Ejecuta:  pytest -q   (desde backend/)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services import anomaly, copilot, pipeline, quality, simulator  # noqa: E402
from app.services.imageio_utils import encode_png, load_image  # noqa: E402
from app.services.segmentation import SegParams  # noqa: E402


def _loaded(sim):
    return load_image(encode_png((sim.image * 255).astype(np.uint8)), "t.png")


def test_particles_count_and_iou():
    sim = simulator.simulate("nanoparticles", seed=1)
    data, imgs = pipeline.run(_loaded(sim), SegParams(), sim.nm_per_px)
    assert 70 <= data["summary"]["count"] <= 110
    assert set(imgs) == {"original", "segmentation", "anomaly", "overlay", "fft"}
    assert data["summary"]["unit"] == "nm"


def test_agglomerate_flagged():
    sim = simulator.simulate("nanoparticles", seed=2)
    data, _ = pipeline.run(_loaded(sim), SegParams(), sim.nm_per_px)
    agg = [i for i in sim.injected if i["type"] == "agglomerate"][0]
    hit = any(abs(r["cx"] - agg["x"]) < 60 and abs(r["cy"] - agg["y"]) < 60 for r in data["anomaly_regions"])
    assert hit, "el aglomerado inyectado debe aparecer como región anómala"


def test_lattice_periodic():
    sim = simulator.simulate("lattice", seed=0)
    data, _ = pipeline.run(_loaded(sim), SegParams(min_area=60), sim.nm_per_px)
    assert data["fft"]["periodic"] is True
    assert data["fft"]["lattice"] == "hexagonal"


def test_quality_detects_blur():
    import cv2
    sim = simulator.simulate("nanoparticles", seed=3)
    sharp = quality.assess_quality(sim.image)["focus_score"]
    blur = quality.assess_quality(cv2.GaussianBlur(sim.image, (0, 0), 6))["focus_score"]
    assert blur < sharp


def test_object_scoring_flags_outlier():
    objs = [{"area_px": 500 + i, "circularity": 0.9, "solidity": 0.95, "aspect_ratio": 1.05,
             "mean_intensity": 0.6, "anomaly_score": 0, "is_anomaly": False, "reasons": []} for i in range(30)]
    objs.append({"area_px": 9000, "circularity": 0.4, "solidity": 0.7, "aspect_ratio": 2.5,
                 "mean_intensity": 0.9, "anomaly_score": 0, "is_anomaly": False, "reasons": []})
    anomaly.score_objects(objs, 3.5, "en")
    assert objs[-1]["is_anomaly"] and not objs[0]["is_anomaly"]


def test_offline_copilot_answers():
    sim = simulator.simulate("cells", seed=0)
    data, _ = pipeline.run(_loaded(sim), SegParams(), sim.nm_per_px)
    ans = copilot.offline_answer(data, "¿cuántas células hay?", "es")
    assert str(data["summary"]["count"]) in ans

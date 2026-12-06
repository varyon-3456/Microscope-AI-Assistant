"""API FastAPI de Microscope AI Assistant."""
from __future__ import annotations

import csv
import io
import json
import shutil
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__, config, db
from .services import copilot, pipeline, report, simulator
from .services.imageio_utils import decode_gray_png16, encode_jpeg, encode_png, load_image
from .services.segmentation import SegParams

app = FastAPI(title="Microscope AI Assistant", version=__version__)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
db.init()
app.mount("/files", StaticFiles(directory=str(config.ANALYSES_DIR)), name="files")


# ---------------------------------------------------------------- helpers
def _folder(aid: str) -> Path:
    if not aid.replace("-", "").isalnum():
        raise HTTPException(400, "id inválido")
    return config.ANALYSES_DIR / aid


def _load_data(aid: str) -> dict:
    p = _folder(aid) / "data.json"
    if not p.exists():
        raise HTTPException(404, "Análisis no encontrado")
    return json.loads(p.read_text(encoding="utf-8"))


def _persist(aid: str, filename: str, source: str, loaded, data: dict, images: dict):
    folder = _folder(aid)
    folder.mkdir(parents=True, exist_ok=True)
    for name, img in images.items():
        (folder / f"{name}.png").write_bytes(encode_png(img))
    # imagen fuente de 16 bits sin pérdida, para re-análisis con otros parámetros
    cv2.imwrite(str(folder / "source16.png"), (np.clip(loaded.gray, 0, 1) * 65535).astype(np.uint16))
    meta = {"id": aid, "filename": filename, "source": source, "scale_factor": loaded.scale_factor,
            "raw_nm_per_px": data["params"].get("nm_per_px")}
    data = {**data, "id": aid, "filename": filename, "source": source}
    (folder / "data.json").write_text(json.dumps(data, default=float), encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    db.save_analysis(aid, filename, source, data)
    return _decorate(data)


def _decorate(data: dict) -> dict:
    aid = data["id"]
    data["images"] = {n: f"/files/{aid}/{n}.png" for n in ("original", "segmentation", "anomaly", "overlay", "fft")}
    return data


def _parse_params(params: Optional[str]) -> dict:
    if not params:
        return {}
    try:
        return json.loads(params)
    except json.JSONDecodeError:
        raise HTTPException(400, "params debe ser JSON válido")


def _run(loaded, p: dict):
    seg = SegParams.from_dict(p)
    nm = p.get("nm_per_px")
    nm = float(nm) if nm not in (None, "", 0) else None
    return pipeline.run(
        loaded, seg, nm,
        anomaly_sensitivity=float(p.get("anomaly_sensitivity", 1.0) or 1.0),
        anomaly_threshold=float(p.get("anomaly_threshold", 3.5) or 3.5),
        lang=p.get("lang", "es"),
    )


# ---------------------------------------------------------------- endpoints
@app.get("/api/health")
def health():
    try:
        from .ml.infer import weights_available
        unet = bool(weights_available())
    except Exception:
        unet = False
    return {"status": "ok", "version": __version__, "claude": copilot.claude_available(),
            "claude_model": config.ANTHROPIC_MODEL if copilot.claude_available() else None,
            "unet_weights": unet, "kinds": list(simulator.KINDS)}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), params: Optional[str] = Form(None)):
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, "Archivo demasiado grande")
    try:
        loaded = load_image(data, file.filename or "")
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    p = _parse_params(params)
    result, images = _run(loaded, p)
    return _persist(uuid.uuid4().hex[:12], file.filename or "image", "upload", loaded, result, images)


class DemoReq(BaseModel):
    kind: str = "nanoparticles"
    seed: int = 0
    params: dict = {}


@app.post("/api/demo")
def demo(req: DemoReq):
    if req.kind not in simulator.KINDS:
        raise HTTPException(400, f"kind debe ser uno de {simulator.KINDS}")
    sim = simulator.simulate(req.kind, seed=req.seed)
    loaded = load_image(encode_png((sim.image * 255).astype(np.uint8)), "demo.png")
    p = {"nm_per_px": sim.nm_per_px, **req.params}
    if req.kind == "lattice":
        p.setdefault("min_area", 60)
    result, images = _run(loaded, p)
    result["ground_truth"] = {"injected": sim.injected, "n_true_objects": int(len(np.unique(
        cv2.connectedComponents(sim.mask)[1])) - 1) if sim.mask.any() else 0}
    return _persist(uuid.uuid4().hex[:12], f"demo_{req.kind}_{req.seed}.png", "simulator", loaded, result, images)


class RerunReq(BaseModel):
    params: dict = {}


@app.post("/api/analyses/{aid}/rerun")
def rerun(aid: str, req: RerunReq):
    folder = _folder(aid)
    src = folder / "source16.png"
    if not src.exists():
        raise HTTPException(404, "Imagen fuente no disponible")
    old = _load_data(aid)
    gray = decode_gray_png16(src.read_bytes())
    from .services.imageio_utils import LoadedImage
    raw_u8 = (gray * 255).astype(np.uint8)
    meta = json.loads((folder / "meta.json").read_text())
    loaded = LoadedImage(gray, raw_u8, meta.get("scale_factor", 1.0), tuple(old["original_shape"]), old["bit_depth"])
    p = {**old["params"], **req.params}
    result, images = _run(loaded, p)
    return _persist(uuid.uuid4().hex[:12], old.get("filename", "image"), old.get("source", "rerun"), loaded, result, images)


@app.get("/api/analyses")
def list_analyses():
    return db.list_analyses()


@app.get("/api/analyses/{aid}")
def get_analysis(aid: str):
    return _decorate(_load_data(aid))


@app.delete("/api/analyses/{aid}")
def delete_analysis(aid: str):
    folder = _folder(aid)
    db.delete_analysis(aid)
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)
    return {"deleted": aid}


@app.get("/api/analyses/{aid}/objects.csv")
def objects_csv(aid: str):
    data = _load_data(aid)
    unit = data["summary"].get("unit", "px")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "area_px", f"area_{unit}2", f"eq_diameter_{unit}", f"perimeter_{unit}", "circularity", "eccentricity",
                "solidity", "aspect_ratio", "mean_intensity", "cx_px", "cy_px", "anomaly_score", "is_anomaly", "reasons"])
    for o in data["objects"]:
        w.writerow([o["id"], o["area_px"], round(o["area"], 4), round(o["eq_diameter"], 4), round(o["perimeter"], 4),
                    o["circularity"], o["eccentricity"], o["solidity"], o["aspect_ratio"], o["mean_intensity"],
                    o["cx"], o["cy"], o["anomaly_score"], int(o["is_anomaly"]), " | ".join(o["reasons"])])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="objects_{aid}.csv"'})


@app.get("/api/analyses/{aid}/report.html", response_class=HTMLResponse)
def report_html(aid: str, lang: str = "es"):
    data = _load_data(aid)
    return HTMLResponse(report.build_html(aid, data, data, _folder(aid), lang),
                        headers={"Content-Disposition": f'attachment; filename="report_{aid}.html"'})


class ChatReq(BaseModel):
    message: str
    history: list = []
    lang: str = "es"


@app.post("/api/analyses/{aid}/chat")
def chat(aid: str, req: ChatReq):
    data = _load_data(aid)
    overlay = cv2.imread(str(_folder(aid) / "overlay.png"))
    jpeg = None
    if overlay is not None:
        h, w = overlay.shape[:2]
        s = min(1.0, 1024 / max(h, w))
        if s < 1:
            overlay = cv2.resize(overlay, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        jpeg = encode_jpeg(overlay)
    return copilot.chat(data, req.message, req.history, req.lang, jpeg)


@app.get("/api/analyses/{aid}/insights")
def insights(aid: str, lang: str = "es"):
    return copilot.local_insights(_load_data(aid), lang)


# ---------------------------------------------------------------- frontend build (producción)
if config.FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(config.FRONTEND_DIST / "assets")), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = config.FRONTEND_DIST / path
        if path and f.is_file():
            return FileResponse(f)
        return FileResponse(config.FRONTEND_DIST / "index.html")

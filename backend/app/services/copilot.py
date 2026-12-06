"""Copiloto: insights basados en reglas (siempre disponible, offline) + chat con
Claude (Anthropic API) cuando hay ANTHROPIC_API_KEY. Claude recibe métricas
estructuradas y la imagen anotada, así que razona sobre datos reales."""
from __future__ import annotations

import base64
import json
import re

from .. import config


def _T(lang, es, en):
    return es if lang == "es" else en


def _fmt_len(v, unit):
    if v is None:
        return "—"
    if unit == "nm" and v >= 1000:
        return f"{v/1000:.2f} µm"
    return f"{v:.1f} {unit}"


def local_insights(d: dict, lang: str = "es") -> list[dict]:
    out = []
    s, q, a, f = d["summary"], d["quality"], d["anomaly_summary"], d["fft"]
    unit = s.get("unit", "px")
    T = lambda es, en: _T(lang, es, en)

    if s["count"] > 0:
        out.append({"level": "info", "title": T("Estructuras detectadas", "Detected structures"),
                    "text": T(f"Se detectaron {s['count']} objetos con diámetro medio {_fmt_len(s['diameter_mean'], unit)} "
                              f"(mediana {_fmt_len(s['diameter_median'], unit)}) y cobertura del {s['coverage']*100:.1f}% de la imagen.",
                              f"{s['count']} objects detected with mean diameter {_fmt_len(s['diameter_mean'], unit)} "
                              f"(median {_fmt_len(s['diameter_median'], unit)}) covering {s['coverage']*100:.1f}% of the image.")})
        pdi = s.get("pdi", 0)
        if pdi > 0.35:
            out.append({"level": "warn", "title": T("Alta polidispersidad", "High polydispersity"),
                        "text": T(f"El índice de dispersión de tamaños es {pdi:.2f} (>0.35): la muestra es heterogénea o hay aglomerados mezclados.",
                                  f"Size dispersion index is {pdi:.2f} (>0.35): the sample is heterogeneous or contains agglomerates.")})
        elif pdi < 0.15 and s["count"] >= 20:
            out.append({"level": "ok", "title": T("Muestra monodispersa", "Monodisperse sample"),
                        "text": T(f"Dispersión de tamaños muy baja ({pdi:.2f}); la distribución es homogénea.",
                                  f"Very low size dispersion ({pdi:.2f}); the distribution is homogeneous.")})
        ce = s.get("clark_evans")
        if ce is not None:
            if ce < 0.8:
                out.append({"level": "warn", "title": T("Distribución espacial agrupada", "Clustered spatial distribution"),
                            "text": T(f"Índice de Clark-Evans {ce:.2f} (<0.8): los objetos tienden a agruparse.",
                                      f"Clark-Evans index {ce:.2f} (<0.8): objects tend to cluster.")})
            elif ce > 1.2:
                out.append({"level": "info", "title": T("Distribución espacial regular", "Regular spatial distribution"),
                            "text": T(f"Índice de Clark-Evans {ce:.2f} (>1.2): separación más regular que el azar.",
                                      f"Clark-Evans index {ce:.2f} (>1.2): more regular spacing than random.")})
    else:
        out.append({"level": "warn", "title": T("Sin objetos detectados", "No objects detected"),
                    "text": T("Prueba a cambiar la polaridad, el método de umbral o reducir el área mínima.",
                              "Try changing polarity, threshold method, or lowering the minimum area.")})

    if a["n_objects"] > 0:
        worst = sorted([o for o in d["objects"] if o["is_anomaly"]], key=lambda o: -o["anomaly_score"])[:3]
        ids = ", ".join(f"#{o['id']}" for o in worst)
        out.append({"level": "alert", "title": T("Objetos anómalos", "Anomalous objects"),
                    "text": T(f"{a['n_objects']} objetos se desvían del comportamiento típico. Más extremos: {ids}.",
                              f"{a['n_objects']} objects deviate from typical behaviour. Most extreme: {ids}.")})
    kinds = {}
    for r in d["anomaly_regions"]:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    names = {
        "defocus": T("región desenfocada", "defocused region"),
        "linear_artifact": T("artefacto lineal (arañazo/rayón)", "linear artifact (scratch)"),
        "bright_anomaly": T("anomalía brillante (contaminación/impureza)", "bright anomaly (contamination/impurity)"),
        "dark_anomaly": T("anomalía oscura (hueco/vacante)", "dark anomaly (void/vacancy)"),
        "texture_anomaly": T("anomalía de textura", "texture anomaly"),
    }
    if kinds:
        desc = ", ".join(f"{n}× {names[k]}" for k, n in kinds.items())
        out.append({"level": "alert", "title": T("Regiones sospechosas", "Suspicious regions"),
                    "text": T(f"El mapa de anomalía marca: {desc}.", f"The anomaly map flags: {desc}.")})
    for w in q["warnings"]:
        out.append({"level": w["level"], "title": T("Calidad de imagen", "Image quality"), "text": w["text"]})
    if f["periodic"]:
        sp = f["dominant_spacing_nm"]
        spt = f"{sp:.3f} nm" if sp else f"{f['dominant_spacing_px']:.1f} px"
        out.append({"level": "info", "title": T("Estructura periódica", "Periodic structure"),
                    "text": T(f"La FFT revela periodicidad ({f['lattice']}), espaciado dominante ≈ {spt}.",
                              f"FFT reveals periodicity ({f['lattice']}), dominant spacing ≈ {spt}.")})
    if not d["calibrated"]:
        out.append({"level": "info", "title": T("Sin calibración", "Not calibrated"),
                    "text": T("Introduce la escala (nm/píxel) para obtener medidas físicas.",
                              "Enter the scale (nm/pixel) to get physical measurements.")})
    return out


# ---------------------------------------------------------------- Claude chat
def compact_context(d: dict) -> dict:
    objs = sorted(d["objects"], key=lambda o: -o["anomaly_score"])[:10]
    return {
        "image": {"width": d["width"], "height": d["height"], "calibrated": d["calibrated"],
                  "nm_per_px": d["nm_per_px"], "unit": d["summary"].get("unit")},
        "summary": {k: v for k, v in d["summary"].items() if k != "histogram"},
        "histogram": d["summary"].get("histogram"),
        "quality": {k: v for k, v in d["quality"].items() if k != "warnings"},
        "quality_warnings": [w["text"] for w in d["quality"]["warnings"]],
        "fft": {k: v for k, v in d["fft"].items() if k != "peaks"},
        "anomaly_summary": d["anomaly_summary"],
        "anomaly_regions": d["anomaly_regions"],
        "top_anomalous_objects": [{k: o[k] for k in ("id", "eq_diameter", "circularity", "solidity",
                                   "aspect_ratio", "mean_intensity", "anomaly_score", "reasons", "cx", "cy")} for o in objs],
        "params": d["params"], "segmentation": d["segmentation"],
    }


SYSTEM = {
    "es": ("Eres Microscope Copilot, un asistente experto en microscopía (SEM/TEM/AFM/óptica) y análisis de imagen. "
           "Recibes métricas estructuradas calculadas por un pipeline de visión por computadora y una imagen anotada "
           "(contornos amarillos = objetos, rojo = objetos anómalos, magenta = regiones sospechosas, mapa de calor = anomalía). "
           "Responde en español, de forma concisa y rigurosa. Basa tus afirmaciones SOLO en los datos entregados; si algo no se "
           "puede concluir, dilo. Sugiere ajustes concretos de parámetros o de adquisición cuando sea útil. No inventes cifras."),
    "en": ("You are Microscope Copilot, an expert assistant in microscopy (SEM/TEM/AFM/optical) and image analysis. "
           "You receive structured metrics from a computer-vision pipeline and an annotated image "
           "(yellow outlines = objects, red = anomalous objects, magenta = suspicious regions, heatmap = anomaly). "
           "Answer concisely and rigorously. Base claims ONLY on the supplied data; say so when something cannot be concluded. "
           "Suggest concrete parameter or acquisition changes when useful. Never invent numbers."),
}


def claude_available() -> bool:
    return bool(config.ANTHROPIC_API_KEY)


def _call_claude(system: str, messages: list, max_tokens: int = 900) -> str:
    import httpx
    r = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": config.ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01",
                 "content-type": "application/json"},
        json={"model": config.ANTHROPIC_MODEL, "max_tokens": max_tokens, "system": system, "messages": messages},
        timeout=60.0,
    )
    r.raise_for_status()
    data = r.json()
    return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()


def chat(d: dict, question: str, history: list | None, lang: str, overlay_jpeg: bytes | None) -> dict:
    history = (history or [])[-8:]
    if claude_available():
        try:
            ctx = json.dumps(compact_context(d), ensure_ascii=False, default=float)
            first = [{"type": "text", "text": f"Datos del análisis (JSON):\n{ctx}"}]
            if overlay_jpeg:
                first.insert(0, {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                           "data": base64.b64encode(overlay_jpeg).decode()}})
            msgs = [{"role": "user", "content": first},
                    {"role": "assistant", "content": _T(lang, "Entendido. Tengo los datos y la imagen anotada. ¿Qué quieres saber?",
                                                       "Understood. I have the data and the annotated image. What would you like to know?")}]
            for m in history:
                if m.get("role") in ("user", "assistant") and m.get("content"):
                    msgs.append({"role": m["role"], "content": str(m["content"])[:4000]})
            msgs.append({"role": "user", "content": question})
            return {"answer": _call_claude(SYSTEM.get(lang, SYSTEM["en"]), msgs), "engine": f"claude:{config.ANTHROPIC_MODEL}"}
        except Exception as exc:
            ans = offline_answer(d, question, lang)
            note = _T(lang, f"\n\n_(Claude no disponible: {type(exc).__name__}; respuesta local.)_",
                      f"\n\n_(Claude unavailable: {type(exc).__name__}; local answer.)_")
            return {"answer": ans + note, "engine": "offline"}
    return {"answer": offline_answer(d, question, lang), "engine": "offline"}


def offline_answer(d: dict, question: str, lang: str) -> str:
    """Respuestas basadas en reglas a partir de las métricas (sin LLM)."""
    ql = question.lower()
    s, q, a, f = d["summary"], d["quality"], d["anomaly_summary"], d["fft"]
    unit = s.get("unit", "px")
    T = lambda es, en: _T(lang, es, en)
    parts = []
    if re.search(r"cu[aá]nt|count|how many|número|number", ql):
        parts.append(T(f"Hay **{s['count']}** objetos detectados.", f"There are **{s['count']}** detected objects."))
    if re.search(r"tama|size|di[aá]metro|diameter", ql) and s["count"]:
        parts.append(T(f"Diámetro medio {_fmt_len(s['diameter_mean'], unit)} ± {_fmt_len(s['diameter_std'], unit)}; "
                       f"rango {_fmt_len(s['diameter_min'], unit)} – {_fmt_len(s['diameter_max'], unit)}.",
                       f"Mean diameter {_fmt_len(s['diameter_mean'], unit)} ± {_fmt_len(s['diameter_std'], unit)}; "
                       f"range {_fmt_len(s['diameter_min'], unit)} – {_fmt_len(s['diameter_max'], unit)}."))
    if re.search(r"anom|defect|problem|outlier|raro|strange|weird", ql):
        parts.append(T(f"{a['n_objects']} objetos anómalos y {a['n_regions']} regiones sospechosas.",
                       f"{a['n_objects']} anomalous objects and {a['n_regions']} suspicious regions."))
    if re.search(r"calidad|quality|foco|focus|ruido|noise", ql):
        parts.append(T(f"Calidad {q['score']}/100 (foco {q['focus_score']}, SNR {q['snr_db']} dB).",
                       f"Quality {q['score']}/100 (focus {q['focus_score']}, SNR {q['snr_db']} dB)."))
    if re.search(r"fft|period|lattice|red|cristal|crystal", ql):
        parts.append(T(f"Periodicidad: {'sí, ' + str(f['lattice']) if f['periodic'] else 'no detectada'}.",
                       f"Periodicity: {'yes, ' + str(f['lattice']) if f['periodic'] else 'not detected'}."))
    if not parts:
        parts = [f"- **{i['title']}**: {i['text']}" for i in d["insights"][:5]]
        parts.insert(0, T("Resumen de lo más relevante:", "Most relevant findings:"))
        parts.append(T("\n_Modo offline: define `ANTHROPIC_API_KEY` para conversar libremente con Claude sobre la imagen._",
                       "\n_Offline mode: set `ANTHROPIC_API_KEY` to chat freely with Claude about the image._"))
    return "\n\n".join(parts) if len(parts) < 3 else "\n".join(parts)

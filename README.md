# 🔬 Microscope AI Assistant

Copiloto inteligente para analizar imágenes de microscopía: carga una imagen, la IA **segmenta estructuras, mide, detecta anomalías, evalúa la calidad, analiza la FFT** y te lo explica (con Claude opcional). Proyecto para el **Machine Learning for Microscopy Hackathon 3** (ver `docs/HACKATHON.md`).

## Qué incluye
- **Segmentación**: CLAHE + umbral (Otsu/adaptativo/triangle) + watershed (h-maxima) · **U-Net (PyTorch)** opcional.
- **Medidas por objeto**: diámetro, área, circularidad, solidez, relación de aspecto, intensidad; calibración en **nm/píxel**; PDI, cobertura, densidad, índice de Clark-Evans.
- **Anomalías** en 2 niveles: por objeto (z-score robusto con motivos) y por región (mapa no supervisado tipo PatchCore-lite) con clasificación (aglomerado/brillante, oscura, desenfoque, lineal, textura).
- **Microscopía autónoma (prototipo)**: sugiere los siguientes ROI y el zoom para re-adquirir.
- **Calidad de imagen**: foco, ruido (Immerkaer), SNR, contraste, saturación, iluminación.
- **FFT**: picos, periodicidad, tipo de red (hexagonal/cuadrada) y espaciado en nm.
- **Gemelo digital**: simulador de imágenes (nanopartículas, células, red atómica) con verdad de terreno → demos, tests y entrenamiento del U-Net sin etiquetar.
- **Copiloto**: hallazgos automáticos ES/EN (offline) + chat con **Claude** (envía métricas + imagen anotada) si defines `ANTHROPIC_API_KEY`.
- **Interfaz React**: visor con zoom/pan, capas, contornos interactivos, tooltip, barra de escala, histograma, tabla ordenable, historial, comparador A/B, exportar CSV e informe HTML.
- **SQLite** para historial y objetos; re-análisis con otros parámetros sin volver a subir la imagen.

## Ejecutar desde VS Code con Python (lo más simple)
```bat
python -m venv .venv
.venv\Scripts\activate
python run.py            :: instala lo que falte, abre http://localhost:8000
```
- `run.py` = app completa (backend + interfaz). Opciones: `--reload` (recarga al editar), `--dev` (frontend Vite con Node), `--port 8010`.
- `analyze.py` = analiza una imagen **sin servidor**: `python analyze.py samples/sample_nanoparticles.png --nm 4` (o `--demo lattice`). Guarda PNGs, CSV, JSON e informe en `resultados/`.
- En VS Code: abre `run.py` y pulsa ▶, o usa F5 con "▶ run.py (app completa)". Para editar: todo el análisis está en `backend/app/services/*.py` (el flujo en `pipeline.py`).

## Instalación alternativa (scripts .bat)
```bat
setup.bat          :: crea venv, instala dependencias y npm install
run_dev.bat        :: backend :8000 + frontend :5173  ->  http://localhost:5173
```
Sin Node.js: `run_nonode.bat` y abre http://localhost:8000 (interfaz precompilada en `frontend/dist`; si ejecutas `npm run build` se reemplaza).
Linux/Mac: `./setup.sh` y `./run_dev.sh`. En VS Code: *Terminal → Run Task → Run all* o F5 (“Backend (FastAPI)”).

## Uso rápido
1. Abre la app y pulsa uno de los **demos** (gemelo digital) o arrastra una imagen (`samples/` trae ejemplos; escala sugerida: partículas 4 nm/px, células 500 nm/px, red 0.02 nm/px).
2. Ajusta parámetros en la barra lateral → **Aplicar y re-analizar**.
3. Haz clic en objetos del visor o de la tabla; activa/desactiva capas.
4. Pregunta al copiloto. Para Claude: copia `backend/.env.example` a `backend/.env` y pon tu `ANTHROPIC_API_KEY`.

## U-Net (opcional)
```bat
cd backend && call .venv\Scripts\activate
pip install -r requirements-ml.txt
python -m app.ml.train --steps 600 --batch 8
```
Crea `backend/weights/unet_synth.pt`; luego elige método **U-Net** en la interfaz (si no hay pesos usa el método clásico automáticamente).

## API (http://localhost:8000/docs)
`POST /api/analyze` · `POST /api/demo` · `GET /api/analyses` · `GET /api/analyses/{id}` · `POST /api/analyses/{id}/rerun` · `POST /api/analyses/{id}/chat` · `GET /api/analyses/{id}/objects.csv` · `GET /api/analyses/{id}/report.html` · `DELETE /api/analyses/{id}`

## Estructura
```
backend/app/services   simulator, segmentation, measurements, anomaly, quality, fft_analysis, pipeline, copilot, report
backend/app/ml         unet, train, infer
backend/app/main.py    API FastAPI      backend/app/db.py  SQLite
backend/tests          pytest           frontend/src       React (Vite)
docs/HACKATHON.md      análisis de la competencia, plan, guion de demo
```

## Estado de verificación
Motor de análisis (simulador, segmentación, anomalías, FFT, calidad, DB, informe, copiloto offline) y **UI en navegador real** probados con un servidor simulado. La API FastAPI, el entrenamiento/inferencia de PyTorch y el chat con Claude **no se pudieron ejecutar** en el entorno de generación (sin acceso a instalar paquetes): revisa con `pytest` y la primera ejecución.

## Despliegue: GitHub + Render
**GitHub** (desde la carpeta del proyecto, en la terminal de VS Code):
```bash
git init
git add .
git commit -m "Microscope AI Assistant"
git branch -M main
git remote add origin https://github.com/TU_USUARIO/microscope-ai-assistant.git
git push -u origin main
```
**Render** (Blueprint): *New → Blueprint* → elige el repo → Render lee `render.yaml`. Si lo haces manualmente (*New → Web Service*):
- Build Command: `pip install --upgrade pip && pip install -r backend/requirements-render.txt`
- Start Command: `cd backend && python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- Health Check Path: `/api/health` · Variable `PYTHON_VERSION=3.11.9`
- Opcional: `ANTHROPIC_API_KEY` para el chat con Claude.

Notas: la interfaz precompilada vive en `frontend/dist` (se sube a GitHub; Render no necesita Node). Si cambias el frontend, ejecuta `npm run build` y haz commit de `frontend/dist`. En el plan gratuito el disco es efímero (el historial se pierde al reiniciar/redesplegar) y el servicio "duerme" tras ~15 min sin uso (la primera visita tarda ~1 min).

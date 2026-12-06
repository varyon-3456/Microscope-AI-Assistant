"""Arranca Microscope AI Assistant.   Uso:  python run.py

  python run.py              -> instala lo que falte, abre http://localhost:8000
  python run.py --reload     -> recarga el backend al editar el código
  python run.py --dev        -> además lanza el frontend Vite en :5173 (requiere Node)
  python run.py --port 8010  -> otro puerto
  python run.py --check      -> solo verifica dependencias

En VS Code: abre este archivo y pulsa ▶ (Run Python File).
"""
import argparse
import importlib
import os
import shutil
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"

# módulo importable -> paquete pip
REQUIRED = {
    "fastapi": "fastapi", "uvicorn": "uvicorn[standard]", "multipart": "python-multipart",
    "numpy": "numpy", "scipy": "scipy", "cv2": "opencv-python-headless", "skimage": "scikit-image",
    "PIL": "pillow", "tifffile": "tifffile", "httpx": "httpx", "dotenv": "python-dotenv", "pydantic": "pydantic",
}


def missing_packages():
    out = []
    for mod, pkg in REQUIRED.items():
        try:
            importlib.import_module(mod)
        except Exception:
            out.append(pkg)
    return out


def ensure_deps():
    miss = missing_packages()
    if not miss:
        return True
    print(f"Faltan paquetes: {', '.join(miss)}\nInstalando con pip…")
    r = subprocess.call([sys.executable, "-m", "pip", "install", *miss])
    if r != 0:
        print("\nNo se pudo instalar automáticamente. Ejecuta:\n"
              f"  {sys.executable} -m pip install -r backend/requirements.txt")
        return False
    return not missing_packages()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--reload", action="store_true")
    ap.add_argument("--dev", action="store_true", help="lanza también el frontend Vite (:5173)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    ok = ensure_deps()
    if a.check:
        print("Dependencias OK" if ok else "Dependencias incompletas")
        sys.exit(0 if ok else 1)
    if not ok:
        sys.exit(1)

    os.chdir(BACKEND)
    sys.path.insert(0, str(BACKEND))

    url = f"http://localhost:{a.port}"
    vite = None
    if a.dev:
        npm = shutil.which("npm")
        if not npm:
            print("npm no encontrado; se omite el frontend de desarrollo.")
        else:
            if not (FRONTEND / "node_modules").exists():
                subprocess.call([npm, "install"], cwd=FRONTEND)
            vite = subprocess.Popen([npm, "run", "dev"], cwd=FRONTEND)
            url = "http://localhost:5173"
    elif not (ROOT / "frontend" / "dist" / "index.html").exists():
        print("Aviso: no hay frontend/dist. Usa --dev (con Node) o compila con 'npm run build'.")

    if not a.no_browser:
        threading.Timer(2.0, lambda: webbrowser.open(url)).start()
    print(f"\n🔬 Microscope AI Assistant -> {url}   (API docs: http://localhost:{a.port}/docs)\n   Ctrl+C para salir\n")

    import uvicorn
    try:
        if a.reload:
            uvicorn.run("app.main:app", host=a.host, port=a.port, reload=True, reload_dirs=[str(BACKEND / "app")])
        else:
            from app.main import app
            uvicorn.run(app, host=a.host, port=a.port)
    finally:
        if vite:
            vite.terminate()


if __name__ == "__main__":
    main()

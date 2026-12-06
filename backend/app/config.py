import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
DB_PATH = DATA_DIR / "microscope.db"
ANALYSES_DIR = DATA_DIR / "analyses"
WEIGHTS_PATH = Path(os.getenv("UNET_WEIGHTS", BASE_DIR / "weights" / "unet_synth.pt"))
FRONTEND_DIST = BASE_DIR.parent / "frontend" / "dist"

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "60"))

DATA_DIR.mkdir(parents=True, exist_ok=True)
ANALYSES_DIR.mkdir(parents=True, exist_ok=True)

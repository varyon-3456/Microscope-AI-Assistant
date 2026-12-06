@echo off
REM Backend (8000) y frontend con recarga en caliente (5173)
start "backend" cmd /k "cd /d %~dp0backend && call .venv\Scripts\activate && python -m uvicorn app.main:app --reload --port 8000"
start "frontend" cmd /k "cd /d %~dp0frontend && npm run dev"
echo Abre http://localhost:5173

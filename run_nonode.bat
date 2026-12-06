@echo off
REM Sin Node: el backend sirve la interfaz precompilada en http://localhost:8000
cd /d %~dp0backend
call .venv\Scripts\activate
python -m uvicorn app.main:app --port 8000

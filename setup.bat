@echo off
REM === Microscope AI Assistant - instalacion (Windows) ===
cd /d %~dp0backend
python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
if not exist .env copy .env.example .env
cd ..\frontend
call npm install
echo.
echo Listo. Ejecuta run_dev.bat

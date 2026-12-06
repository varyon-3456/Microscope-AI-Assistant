#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/backend"
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements-dev.txt
[ -f .env ] || cp .env.example .env
cd ../frontend && npm install
echo "Listo. Ejecuta ./run_dev.sh"

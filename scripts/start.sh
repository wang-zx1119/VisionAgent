#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -x .venv/bin/python && -f apps/web/dist/index.html ]] || { echo 'Run scripts/setup.sh first.' >&2; exit 1; }
exec .venv/bin/python -m uvicorn apps.api.main:app --host 127.0.0.1 --port "${PORT:-8765}"

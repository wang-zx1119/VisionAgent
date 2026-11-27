#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-all}"
case "$profile" in all|image|video|spatial|ocr|mcp) ;; *) exit 2 ;; esac
export UV_CACHE_DIR="$PWD/.local/uv"
uv pip install --python .venv/bin/python -r "locks/vision-$profile.txt"
if [[ "$profile" == all || "$profile" == video ]]; then
  uv pip install --python .venv/bin/python --no-deps supervision==0.26.1
fi
if [[ "$profile" == all || "$profile" == ocr ]]; then
  uv pip install --python .venv/bin/python --no-deps rapidocr-onnxruntime==1.4.4
fi

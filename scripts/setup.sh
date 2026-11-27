#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-cpu}"
case "$profile" in
  cpu) index=cpu ;;
  cuda|cuda-low) index=cu128 ;;
  remote) index= ;;
  *) echo "Use cpu, cuda-low, cuda or remote." >&2; exit 2 ;;
esac
command -v uv >/dev/null
command -v npm >/dev/null
export UV_CACHE_DIR="$PWD/.local/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.local/python"
export UV_PYTHON_BIN_DIR="$PWD/.local/bin"
export npm_config_cache="$PWD/.local/npm-cache"
uv python install 3.12.16 --no-bin
if [[ ! -x .venv/bin/python ]]; then uv venv .venv --python 3.12.16 --managed-python; fi
uv pip install --python .venv/bin/python -r requirements.lock
if [[ -n "$index" ]]; then
  uv pip install --python .venv/bin/python --index-url "https://download.pytorch.org/whl/$index" \
    -c requirements-torch.txt "torch==2.10.0+$index" "torchvision==0.25.0+$index"
  .venv/bin/python -m scripts.download_model
fi
npm --prefix apps/web ci
npm --prefix apps/web run build
if [[ ! -f .env ]]; then sed "s/^DEVICE=auto$/DEVICE=$profile/" .env.example > .env; fi
.venv/bin/python -m scripts.diagnose

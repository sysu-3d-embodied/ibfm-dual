#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export GIT_LFS_SKIP_SMUDGE=1
git submodule update --init
PYTHON="${PYTHON:-python3.10}"
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3,10), "Python 3.10 required"'
mkdir -p .runtime/tmp .runtime/pip .runtime/cache
export TMPDIR="$ROOT/.runtime/tmp" PIP_CACHE_DIR="$ROOT/.runtime/pip" XDG_CACHE_HOME="$ROOT/.runtime/cache"
"$PYTHON" -m venv .venv
PYPI_INDEX="${IBFM_PYPI_INDEX_URL:-https://pypi.org/simple}"
TORCH_INDEX="${IBFM_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
.venv/bin/python -m pip install --index-url "$PYPI_INDEX" 'pip>=24'
.venv/bin/python -m pip install --index-url "$TORCH_INDEX" torch==2.8.0
.venv/bin/python -m pip install --index-url "$PYPI_INDEX" -r requirements-runtime.txt
.venv/bin/python tools/download_assets.py "$@"
echo 'Ready. Run: GPU_ID=0 bash run.sh --render'

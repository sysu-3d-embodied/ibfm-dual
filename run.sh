#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export IBFM_ROOT="$ROOT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$ROOT/.runtime/tmp" XDG_CACHE_HOME="$ROOT/.runtime/cache"
export MPLCONFIGDIR="$ROOT/.runtime/matplotlib" CUDA_CACHE_PATH="$ROOT/.runtime/cuda"
export HF_HOME="$ROOT/.runtime/huggingface" TORCH_HOME="$ROOT/.runtime/torch"
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${MUJOCO_GL:-egl}"
if [[ -n "${GPU_ID:-}" ]]; then export CUDA_VISIBLE_DEVICES="$GPU_ID"; fi
# EGL uses physical device indices independently of CUDA_VISIBLE_DEVICES.
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-${GPU_ID:-0}}"
export PYTHONPATH="$ROOT/repo/ibfm/tasks/common/code_overlay:$ROOT/repo/ibfm${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH"
PYTHON="${IBFM_PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then echo "Create the environment first: bash setup.sh" >&2; exit 1; fi
cd "$ROOT/repo/ibfm"
exec "$PYTHON" "$ROOT/sim/simulate.py" "$@"

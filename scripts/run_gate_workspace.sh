#!/bin/bash
# Keep all training dependencies, downloads, caches and results in one workspace.
set -euo pipefail
GATE_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GATE_WORK="$(dirname -- "$GATE_REPO")"
export TMPDIR="$GATE_WORK/tmp"
export XDG_CACHE_HOME="$GATE_WORK/cache/xdg"
export XDG_CONFIG_HOME="$GATE_WORK/config"
export PIP_CACHE_DIR="$GATE_WORK/cache/pip"
export TORCH_HOME="$GATE_WORK/cache/torch"
export HF_HOME="$GATE_WORK/cache/hf"
export MPLCONFIGDIR="$GATE_WORK/cache/mpl"
export CUDA_CACHE_PATH="$GATE_WORK/cache/cuda"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$GATE_WORK/.venv/lib/python3.10/site-packages:$GATE_REPO${PYTHONPATH:+:$PYTHONPATH}"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_CONFIG_FILE=/dev/null
export PIP_INDEX_URL=https://pypi.org/simple
export PIP_EXTRA_INDEX_URL=
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH"
cd -- "$GATE_REPO"
if [[ "${1:-}" == "--setup" ]]; then
    if ! python3 -m venv "$GATE_WORK/.venv"; then
        # Backend images can omit ensurepip while supplying system pip/Torch.
        python3 -m venv --without-pip --system-site-packages "$GATE_WORK/.venv"
        python3 -m pip install --prefix "$GATE_WORK/.venv" --ignore-installed --no-deps pip==25.3
    fi
    "$GATE_WORK/.venv/bin/python" -m pip install -r requirements-gate-gpu.txt
    exit
fi
exec "$GATE_WORK/.venv/bin/python" "$@"

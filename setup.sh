#!/usr/bin/env bash
# Set up the environment with uv (tested in nvidia/cuda:13.1.2-cudnn-devel-ubuntu24.04).
#
#   bash setup.sh
#
# Creates .venv/ from uv.lock (uv downloads Python 3.14 if it is missing), writes
# .env with the default torch device (cuda if an NVIDIA GPU is visible, else cpu),
# and checks that torch imports and sees the GPU.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
    echo "error: uv is not installed (https://docs.astral.sh/uv/getting-started/installation/)" >&2
    exit 1
fi

# Python 3.14 + locked dependencies (CUDA 13 torch wheels on Linux).
uv sync --locked

# Default device for every flowlm entry point; an existing .env is left alone.
if [ ! -f .env ]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        device=cuda
    else
        device=cpu
    fi
    sed "s/^FLOWLM_DEVICE=.*/FLOWLM_DEVICE=${device}/" .env.example > .env
    echo "wrote .env with FLOWLM_DEVICE=${device}"
else
    echo ".env exists, leaving it as is: $(grep '^FLOWLM_DEVICE=' .env || echo 'FLOWLM_DEVICE unset')"
fi

uv run python - <<'EOF'
import torch

import flowlm.device

device = flowlm.device.resolve_device()
print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}, flowlm device: {device}")
if device.type == "cuda":
    if not torch.cuda.is_available():
        raise SystemExit("error: FLOWLM_DEVICE is cuda but torch cannot see a GPU")
    print(f"GPU: {torch.cuda.get_device_name(device)}")
EOF

echo "setup done. Fast tests: uv run pytest"

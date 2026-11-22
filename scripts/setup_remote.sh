#!/usr/bin/env bash
# One-time setup on the GPU box. Run from the repo root. Usage: scripts/setup_remote.sh [hf-model-id]
set -euo pipefail
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --extra gpu
nvidia-smi
uv run python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.device_count())"
# Pre-download weights (~65GB for Qwen3-32B). Point HF_HOME at a big volume if the root disk is small.
MODEL="${1:-Qwen/Qwen3-32B}"
uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')"

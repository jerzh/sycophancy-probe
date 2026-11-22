#!/usr/bin/env bash
# Usage: scripts/run_all.sh configs/qwen3_32b.yaml [--set key=value ...]
set -euo pipefail
CFG="$1"; shift
for stage in data generate labels activations probes; do
  echo "=== $stage ==="
  uv run python -m "syco_probe.$stage" --config "$CFG" "$@"
done

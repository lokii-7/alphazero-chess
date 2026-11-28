#!/usr/bin/env bash
set -euo pipefail

EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$EVAL_DIR/.." && pwd)"
cd "$PROJECT_DIR"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  PY="$PROJECT_DIR/.venv/bin/python"
else
  PY="python3"
fi

"$PY" -m eval.stockfish_gauntlet \
  --start-elo 700 \
  --end-elo 1500 \
  --step-elo 100 \
  --games-per-elo 16 \
  --concurrent-games 16 \
  --simulations 1024 \
  --bf16 \
  --channels-last \
  "$@"

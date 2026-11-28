#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  PY="$PROJECT_DIR/.venv/bin/python"
else
  PY="python3"
fi

CHECKPOINT="checkpoints/chess_rtx4050.pt"
RESUME_ARGS=()
if [[ -f "$CHECKPOINT" ]]; then
  RESUME_ARGS=(--resume "$CHECKPOINT")
fi

"$PY" - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print("CUDA is unavailable in this Python environment; refusing to start CPU training.", file=sys.stderr)
    print(f"torch={torch.__version__} torch_cuda_build={torch.version.cuda}", file=sys.stderr)
    raise SystemExit(2)

print(f"GPU={torch.cuda.get_device_name(0)} torch={torch.__version__} cuda={torch.version.cuda}")
PY

# RTX 4050 laptop profile. Uses multiprocess CPU workers + batched GPU inference,
# MCTS subtree reuse, playout-cap randomization, and value-based resignation.
# Checkpoints and replay snapshots resume safely across interruptions.
"$PY" -m Chess.train \
  --channels 96 \
  --blocks 8 \
  --iterations 200 \
  --games-per-iteration 32 \
  --self-play-batch 48 \
  --workers 6 \
  --simulations 96 \
  --playout-cap-prob 0.35 \
  --resign-threshold -0.92 \
  --temperature-moves 24 \
  --max-plies 300 \
  --replay-size 80000 \
  --batch-size 256 \
  --training-steps 256 \
  --learning-rate 0.0003 \
  --weight-decay 0.0001 \
  --checkpoint "$CHECKPOINT" \
  --device cuda \
  --seed 7 \
  "${RESUME_ARGS[@]}"

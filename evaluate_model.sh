#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

python3 -m MCTS.evaluate \
  --checkpoint checkpoints/go_5x5_decent.pt \
  --games 1 \
  --baseline-games 8 \
  --simulations 128 \
  --delay 0.35

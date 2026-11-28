#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

CHECKPOINT="checkpoints/go_5x5_decent.pt"
RESUME_ARGS=()
if [[ -f "$CHECKPOINT" ]]; then
  RESUME_ARGS=(--resume "$CHECKPOINT")
fi

# A practical 5x5 run for this compact implementation. The checkpoint is
# written after every iteration, so an interrupted run keeps its latest model.
python3 -m MCTS.train \
  --board-size 5 \
  --hidden-channels 32 \
  --num-blocks 2 \
  --iterations 20 \
  --games-per-iteration 8 \
  --simulations 32 \
  --temperature-moves 10 \
  --max-moves 30 \
  --replay-size 10000 \
  --batch-size 64 \
  --training-steps 64 \
  --learning-rate 0.001 \
  --weight-decay 0.0001 \
  --checkpoint "$CHECKPOINT" \
  --seed 7 \
  "${RESUME_ARGS[@]}"

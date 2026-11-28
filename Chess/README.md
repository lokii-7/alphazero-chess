# `Chess/` — Full-Game AlphaZero Chess

> **TL;DR**
> Complete AlphaZero Chess pipeline with `python-chess` rule verification, a C++17 bitboard + LibTorch JIT MCTS engine, PGN supervised pretraining, evaluation against UCI engines (e.g., Stockfish), and a Pygame GUI.
>
> ```bash
> # Smoke-test training on CPU or CUDA
> python3 -m Chess.train --iterations 1 --games-per-iteration 1 --simulations 8 \
>   --channels 32 --blocks 2 --training-steps 2 --batch-size 8 --checkpoint /tmp/chess-smoke.pt
>
> # Evaluate a checkpoint against the built-in greedy baseline
> python3 -m Chess.evaluate --checkpoint checkpoints/chess_rtx4050.pt --opponent greedy --games 10
>
> # Play against a checkpoint with mouse clicks
> python3 -m Chess.play --checkpoint checkpoints/chess_rtx4050.pt --color white
> ```

---

## What's in This Directory

| File | Description |
| :--- | :--- |
| `__init__.py` | Package exports (`ChessState`, `ChessNetwork`, `MCTS`, `MoveEncoder`, `self_play_game`, `self_play_games`) |
| `engine.py` | `ChessState`, `MoveEncoder` (`8x8x73` LUTs), `ChessNetwork`, `MCTS`, `EMAWeights`, `BucketedCUDAGraphNetwork`, and pooled Python self-play |
| `cpp_engine.cpp` | C++17 bitboard chess engine, `119x8x8` encoder, double-buffered multi-threaded MCTS, LibTorch JIT runner, and multi-threaded PGN parser |
| `cpp_backend.py` | JIT-compiles `cpp_engine.cpp` (`az_chess_cpp`) via `torch.utils.cpp_extension` and bridges Python/LibTorch self-play |
| `parallel.py` | `PersistentSelfPlayServer`: persistent CPU worker processes using `SharedMemory` with dynamic GPU batch coalescing |
| `pretrain.py` | Supervised pretraining CLI on `.pgn`, `.pgn.gz`, `.pgn.zst`, and `.zip` archives with tensor caching |
| `train.py` | Main RL self-play training CLI (`FlatReplayBuffer`, `PretrainMixBuffer`, EMA, cosine LR, periodic eval, resume) |
| `evaluate.py` | Evaluation CLI matching checkpoints against `random`, `greedy`, another `checkpoint`, or a `uci` engine |
| `play.py` | Interactive Pygame chessboard to play against any saved checkpoint |

---

## How to Run & Use

All CLI modules should be invoked from the **repository root** with `python3 -m Chess.<module>`.

### 1. Supervised Pretraining (`pretrain.py`)

Bootstrap policy and value weights from PGN games (e.g., Lichess 2000+ Elo):

```bash
python3 -m Chess.pretrain \
  --pgn path/to/games.pgn.zst \
  --cpp-pgn --parse-workers 7 --min-elo 2000 \
  --channels 128 --blocks 10 --se --bn --conv-policy --wdl \
  --epochs 4 --batch-size 512 --cache-path /tmp/pretrain_cache.pt \
  --checkpoint checkpoints/chess_pretrained.pt
```

Key options:
- `--pgn`: one or more `.pgn`, `.pgn.gz`, `.pgn.zst` (requires `zstandard`), or `.zip` files.
- `--cpp-pgn`: uses the multi-threaded C++ SAN PGN parser instead of `python-chess`.
- `--skip-opening-plies` / `--sample-stride`: filter opening book moves and reduce position correlation.
- `--cache-path`: saves parsed `(states, actions, values)` tensors so later runs or `--pretrain-mix` skip re-parsing.

### 2. Self-Play RL Training (`train.py`)

```bash
# Single-process GPU/CPU training
python3 -m Chess.train --channels 96 --blocks 8 --iterations 50 --simulations 96

# Multiprocess Python workers with SharedMemory GPU coalescing
python3 -m Chess.train --workers 6 --self-play-batch 48 --simulations 96 --device cuda

# Fastest: C++ bitboard MCTS + LibTorch JIT + modern head options
python3 -m Chess.train \
  --cpp-mcts --cpp-jit --workers 7 --self-play-batch 224 \
  --channels 192 --blocks 15 --se --bn --conv-policy --wdl \
  --bf16 --channels-last --compile --device cuda
```

Resuming & mixing:
- `--resume checkpoints/my_ckpt.pt` automatically restores architecture flags, model weights, EMA (if present), optimizer state, and replay buffer (`<ckpt>.replay.pt` or `--replay-path`).
- Add `--reset-optimizer` when transitioning from a supervised pretrain checkpoint into RL.
- Add `--pretrain-cache <path> --pretrain-mix 0.20` to mix supervised positions into each RL batch.

### 3. Evaluation (`evaluate.py`)

```bash
# Against built-in 1-ply material/mate greedy heuristic
python3 -m Chess.evaluate --checkpoint checkpoints/chess_rtx4050.pt --opponent greedy --games 20

# Against another checkpoint (using EMA weights if saved)
python3 -m Chess.evaluate --checkpoint ckpt_a.pt --use-ema \
  --opponent checkpoint --opponent-checkpoint ckpt_b.pt --games 20

# Against Stockfish / any UCI engine
python3 -m Chess.evaluate --checkpoint checkpoints/chess_rtx4050.pt \
  --opponent uci --uci-engine /usr/games/stockfish --uci-elo 1320 --games 20
```

### 4. Interactive Play (`play.py`)

```bash
python3 -m Chess.play --checkpoint checkpoints/chess_rtx4050.pt --color white --simulations 256
```

Click a piece to highlight legal destinations, then click a target square. Promotion choices appear as clickable buttons.

### 5. Python API

```python
import torch
from Chess import ChessNetwork, ChessState, MCTS

net = ChessNetwork(channels=96, blocks=8).eval()
state = ChessState.initial()
root = MCTS(net, simulations=64, device=torch.device("cpu"), amp=False).search(state)
legal_actions, probs = root.visit_probs_compact(temperature=0.0)
```

---

## Technical Details

### Board & Action Encoding
- **State tensor (`119 x 8 x 8`)**: Canonicalized from the side-to-move's perspective (ranks/files flipped for Black). Includes 8 historical positions (`8 x 12 = 96` piece planes) plus 23 metadata planes (castling rights, en-passant square, halfmove/fullmove clocks, check/repetition/side-to-move/insufficient-material flags, legal-move tactical indicators, and normalized non-king piece counts).
- **Action space (`4,672 = 8 x 8 x 73`)**: Precomputed O(1) lookup tables (`_ENCODE_LUT`, `_DECODE_LUTS`) mapping `(from_square, to_square, promotion)` to 56 queen-like sliding moves, 8 knight jumps, and 9 underpromotions (N/B/R x 3 directions).

### Network Variants (`ChessNetwork`)
- Residual tower (`--channels`, `--blocks`) with optional Squeeze-and-Excitation (`--se`) and `BatchNorm2d` (`--bn`, default `GroupNorm`).
- **Policy head**: Classic flattened linear head, or convolutional `8x8x73` head (`--conv-policy`).
- **Value head**: Scalar `tanh` MSE head, or 3-class Win/Draw/Loss (`--wdl`) trained with cross-entropy (`forward_train` returns logits; `forward` converts to `P(win) - P(loss)` for MCTS).

### Self-Play & Training Optimizations
- **Three MCTS backends**:
  1. `self_play_pool` (`engine.py`): Single-process batched Python MCTS with subtree reuse and optional `BucketedCUDAGraphNetwork` (`--cuda-graphs`).
  2. `PersistentSelfPlayServer` (`parallel.py`): Persistent worker processes communicating via `multiprocessing.shared_memory.SharedMemory` with dynamic GPU batch coalescing (`--target-eval-batch`, `--batch-coalesce-ms`).
  3. `cpp_self_play_pool` (`cpp_backend.py` + `cpp_engine.cpp`): Multi-threaded C++17 bitboard MCTS with node arena, transposition eval cache, double-buffered eval slots, and optional zero-GIL LibTorch TorchScript inference (`--cpp-jit`). Set `AZ_CPP_BUILD_DIR` to control where the `az_chess_cpp` extension is cached.
- **Search & RL techniques**: Playout-cap randomization (`--playout-cap-prob`, `--fast-simulations`), First Play Urgency reduction (`--fpu-reduction`), KataGo forced playouts & policy target pruning (`--forced-playouts`, `--policy-pruning`), random opening plies, value-based resignation (`--resign-threshold`), `FlatReplayBuffer` (half-precision contiguous ring buffer with CUDA copy-stream prefetching and `--surprise-weight`), EMA shadow weights (`--ema-decay`), and linear warmup + cosine LR decay (`--warmup-iters`, `--lr-min`).

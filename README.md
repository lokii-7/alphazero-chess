# alphazero-chess

![AlphaZero Chess Self-Play & Architecture Preview](./alphazero_preview.gif)

> **TL;DR**
> Two self-contained AlphaZero implementations in PyTorch: a full-rule **Chess** engine (`Chess/`) with a C++17 bitboard + LibTorch JIT self-play backend, PGN pretraining, a Chess.com-style interactive GUI (`eval/`), and a Stockfish gauntlet (~**1360 Elo** vs native Stockfish 17.1 `UCI_Elo` at 1024 MCTS sims after 49 H100 RL iterations), plus a compact **Go** learning sandbox (`MCTS/`).
>
> ```bash
> # 1. Install PyTorch (CUDA recommended) + Chess/UI dependencies
> python3 -m pip install -r requirements-chess.txt
>
> # 2. Run the unit & C++ integration tests
> python3 -m unittest discover -s tests -v
>
> # 3. Play against the included Chess checkpoint in the Chess.com-style UI
> ./eval/play.sh
> ```

---

## What's in This Directory

### Subdirectories

| Folder | Description | Docs |
| :--- | :--- | :--- |
| `Chess/` | Full-rule Chess AlphaZero (Python + C++17 bitboard/MCTS, PGN pretraining, evaluation, Pygame UI) | [`Chess/README.md`](./Chess/README.md) |
| `eval/` | Chess.com-style interactive Pygame GUI to play human vs. trained MCTS policy | [`eval/README.md`](./eval/README.md) |
| `MCTS/` | Compact, readable AlphaZero implementation for Go (default 5x5) | [`MCTS/README.md`](./MCTS/README.md) |
| `checkpoints/` | Saved model checkpoints and sample training log | [`checkpoints/README.md`](./checkpoints/README.md) |
| `tests/` | Unit and end-to-end tests for Python & C++ Chess pipelines | [`tests/README.md`](./tests/README.md) |

### Root Files & Scripts

| File | Purpose |
| :--- | :--- |
| `train_chess.sh` | Launch/resume Chess self-play training tuned for an RTX 4050 (8 GB) laptop GPU |
| `play_chess.sh` | Play Chess interactively with mouse clicks against `checkpoints/chess_rtx4050.pt` |
| `train_h100.pbs` | PBS cluster job script for two-stage PGN pretraining + C++ LibTorch JIT RL on an H100 GPU |
| `train_decent.sh` | Train/resume the compact 5x5 Go agent (`checkpoints/go_5x5_decent.pt`) |
| `evaluate_model.sh` | Watch live 5x5 Go self-play in the terminal and benchmark against a random player |
| `requirements-chess.txt` | Python dependencies (`python-chess>=1.999`, `pygame>=2.5`) beyond PyTorch |
| `.gitignore` | Ignores caches, virtualenvs, compiled `.so` artifacts, PGN datasets, and `*.replay.pt` (>100 MB) |
| `AlphaZero.pdf` | Reference AlphaZero paper |

---

## How to Run the Root Scripts

### Install Dependencies

Install a PyTorch build matching your system (CUDA or CPU) first, then install the remaining packages:

```bash
python3 -m pip install -r requirements-chess.txt
```

### Chess (Laptop RTX 4050 Profile)

```bash
# Train or automatically resume checkpoints/chess_rtx4050.pt (requires CUDA)
./train_chess.sh

# Play against the trained checkpoint in the Chess.com-style UI (auto-uses H100 weights if present)
./eval/play.sh

# Or run the Stockfish Elo gauntlet (700-1500 Elo)
./eval/stockfish_gauntlet.sh

# Legacy minimal Pygame board
./play_chess.sh
```

Both scripts look for `$PYTHON_BIN`, then `./.venv/bin/python`, then `python3`. Override the interpreter with:

```bash
PYTHON_BIN=/path/to/python ./train_chess.sh
```

> **Note:** `train_chess.sh` intentionally exits if `torch.cuda.is_available()` is false so it will not silently fall back to slow CPU training. For a quick CPU smoke test, invoke `Chess.train` directly (see [`Chess/README.md`](./Chess/README.md)).

### Chess (Cluster / H100 Profile via PBS)

`train_h100.pbs` runs a 192-channel, 15-block SE-ResNet pipeline (optional C++ PGN pretraining followed by C++ LibTorch JIT self-play):

```bash
qsub train_h100.pbs
```

Environment variables recognized by `train_h100.pbs`:
- `AZ_CACHE_ROOT` — scratch directory for Torch/Triton/C++ build caches and replay snapshots (defaults to `${TMPDIR:-/tmp}/${USER:-alphazero}_cache`).
- `AZ_PGN_DIR` — directory scanned for `.pgn`, `.pgn.gz`, `.pgn.zst`, or `.zip` files for Stage 1 pretraining (defaults to `$AZ_CACHE_ROOT/pgn`).
- `CONDA_SH` / `AZ_CONDA_ENV` — optional path to `conda.sh` and environment name to activate inside the PBS job.

### Go (5x5 Educational Profile)

```bash
# Train or resume 5x5 Go (saves checkpoints/go_5x5_decent.pt every iteration)
./train_decent.sh

# Watch live terminal games and evaluate vs. a random baseline
./evaluate_model.sh
```

---

## Technical Details

### Architecture Comparison

| Aspect | `MCTS/` (Go) | `Chess/` (Chess) |
| :--- | :--- | :--- |
| **Board & Rules** | Pure Python `GoState` (simple-ko, area scoring) | `python-chess` + custom C++17 bitboard engine (`perft`-verified) |
| **Input Planes** | 5 planes (current/previous stones + constant) | 119 planes (8 historical half-move frames + castling, turn, move-count, material) |
| **Action Space** | `board_size^2 + 1` (26 for 5x5) | `8 x 8 x 73 = 4,672` AlphaZero move encoding |
| **Network** | ResNet (`BatchNorm2d`, scalar `tanh` value) | ResNet with optional SE blocks, `BatchNorm2d`/`GroupNorm`, `conv_policy`, and 3-class `WDL` head |
| **Self-Play** | Single-process Python MCTS | Pooled Python MCTS, shared-memory `PersistentSelfPlayServer`, or multi-threaded C++ + LibTorch JIT |

### Hardware Profiles & Strength Notes

- **RTX 4050 (`train_chess.sh`)**: 96 channels, 8 residual blocks (~2.04M parameters), 6 persistent CPU worker processes coalescing GPU batches, subtree reuse, playout-cap randomization, and value-based resignation.
- **H100 (`train_h100.pbs`)**: 192 channels, 15 residual blocks with SE, BatchNorm, convolutional `8x8x73` policy head, WDL value head, `bfloat16` + `channels_last` + `torch.compile`, double-buffered C++ MCTS + LibTorch JIT (`--cpp-mcts --cpp-jit`), KataGo-style FPU reduction, EMA weights, cosine LR warmup/decay, and optional 20% pretrain replay mixing.
- **Strength expectation**: The tracked `checkpoints/chess_rtx4050.pt` (15 iterations, 480 games) is a lightweight starting checkpoint; the 8-hour H100 checkpoint (`chess_h100_v2.pt`, iteration 49, 13,720 self-play games after 800k-position PGN pretraining) reaches **~1360 Elo** against native Stockfish 17.1 at 1,024 MCTS simulations (see gauntlet results below).

### Stockfish 17.1 Benchmark (`chess_h100_v2.pt`, `1024` MCTS Sims)

Measured via `./eval/stockfish_gauntlet.sh` (`16` games per level — 8 White / 8 Black — using EMA weights; full logs in [`checkpoints/stockfish_gauntlet.log`](./checkpoints/stockfish_gauntlet.log) and [`checkpoints/stockfish_gauntlet.json`](./checkpoints/stockfish_gauntlet.json)):

| Target Elo | Stockfish Mode | MCTS W / D / L | As White / As Black | Score |
| :--- | :--- | :---: | :---: | :---: |
| `700` | Calibrated sub-floor (`Skill 0`, `nodes=20`, `40% rand`) | **16 / 0 / 0** | `8/0/0` / `8/0/0` | `1.000` |
| `800` | Calibrated sub-floor (`Skill 0`, `nodes=35`, `30% rand`) | **16 / 0 / 0** | `8/0/0` / `8/0/0` | `1.000` |
| `900` | Calibrated sub-floor (`Skill 0`, `nodes=60`, `22% rand`) | **16 / 0 / 0** | `8/0/0` / `8/0/0` | `1.000` |
| `1000` | Calibrated sub-floor (`Skill 0`, `nodes=120`, `14% rand`) | **12 / 1 / 3** | `6/1/1` / `6/0/2` | `0.781` |
| `1100` | Calibrated sub-floor (`Skill 1`, `nodes=250`, `8% rand`) | **12 / 1 / 3** | `7/0/1` / `5/1/2` | `0.781` |
| `1200` | Calibrated sub-floor (`Skill 2`, `nodes=500`, `3% rand`) | **6 / 5 / 5** | `4/3/1` / `2/2/4` | `0.531` |
| `1300` | Calibrated sub-floor (`Skill 3`, `nodes=1000`, `0% rand`) | **2 / 3 / 11** | `2/0/6` / `0/3/5` | `0.219` |
| `1400` | **Native `UCI_Elo=1400`** | **5 / 4 / 7** | `4/1/3` / `1/3/4` | `0.438` |
| `1500` | **Native `UCI_Elo=1500`** | **4 / 2 / 10** | `3/1/4` / `1/1/6` | `0.312` |

> **Anchor note:** Stockfish 17.1 enforces a minimum native `UCI_Elo` of `1320`. Against calibrated native levels (`1400` and `1500`), scores of `0.438` and `0.312` both correspond to **~1356–1363 Elo** (`Skill Level 3` at `1000` nodes without `UCI_Elo` calibration plays stronger tactically than native `UCI_Elo=1400`).

### Acknowledgements

The Chess environment and `8x8x73` action-space design were informed by public GitHub implementations such as [VladMihaiNechita/AlphaZero-Chess](https://github.com/VladMihaiNechita/AlphaZero-Chess) and [lirockyzhang/alpha-zero-chess](https://github.com/lirockyzhang/alpha-zero-chess).

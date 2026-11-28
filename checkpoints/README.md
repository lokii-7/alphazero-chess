# `checkpoints/` — Saved Models & Logs

> **TL;DR**
> Pre-existing training checkpoints for 5x5 Go and RTX 4050 Chess. Ready to play, evaluate, or resume training right away.
>
> ```bash
> # Play against the Chess checkpoint
> ./play_chess.sh
>
> # Watch & benchmark the 5x5 Go checkpoint
> ./evaluate_model.sh
> ```

---

## What's in This Directory

| File | Description | Tracked on GitHub? |
| :--- | :--- | :--- |
| `chess_h100_v2.pt` | H100 `ChessNetwork` checkpoint (`192` channels, `15` blocks, SE+BN+ConvPolicy+WDL+EMA, iter `49`, `13,720` games, ~174 MB) | No (`.gitignore`d; >100 MB GitHub limit) |
| `chess_pretrained_192x15_v2.pt` | Stage-1 supervised PGN pretrained checkpoint (`192` channels, `15` blocks, 800k positions, ~131 MB) | No (`.gitignore`d; >100 MB GitHub limit) |
| `chess_rtx4050.pt` | Chess `ChessNetwork` checkpoint (`96` channels, `8` blocks, iteration `15`, `480` self-play games, ~24 MB) | Yes |
| `chess_rtx4050.replay.pt` | `FlatReplayBuffer` snapshot (`52,010` samples at iteration 15, ~804 MB) | No (`.gitignore`d; >100 MB GitHub limit) |
| `go_5x5_decent.pt` | 5x5 Go `Network` checkpoint (`32` hidden channels, `2` blocks, iteration `21`, ~519 KB) | Yes |
| `stockfish_gauntlet.log` | W/D/L benchmark log for `chess_h100_v2.pt` (`sims=1024`) vs Stockfish 17.1 (`700–1500` Elo) | Yes |
| `stockfish_gauntlet.json` | Structured JSON metrics from the Stockfish 17.1 gauntlet | Yes |
| `train_chess.log` | Sample unbuffered training log from the 15-iteration RTX 4050 Chess run | Yes |

---

## How to Use

### Chess Checkpoint (`chess_rtx4050.pt`)

```bash
# Play interactively with mouse clicks
python3 -m Chess.play --checkpoint checkpoints/chess_rtx4050.pt --color white --simulations 256

# Evaluate against greedy material baseline (or random / uci)
python3 -m Chess.evaluate --checkpoint checkpoints/chess_rtx4050.pt --opponent greedy --games 20

# Resume training (automatically loads chess_rtx4050.replay.pt if present locally)
./train_chess.sh
```

### Go Checkpoint (`go_5x5_decent.pt`)

```bash
# Watch live terminal self-play + random baseline evaluation
python3 -m MCTS.evaluate --checkpoint checkpoints/go_5x5_decent.pt --games 1 --baseline-games 8

# Resume training for more iterations
python3 -m MCTS.train --resume checkpoints/go_5x5_decent.pt --iterations 20
```

---

## Technical Details

### Checkpoint Format (`.pt`)

Both `Chess/train.py` and `MCTS/train.py` save standard PyTorch dictionaries (load with `torch.load(path, map_location=..., weights_only=False)`):
- `iteration` (`int`): last completed training iteration.
- `model` (`state_dict`): network weights.
- `optimizer` (`state_dict`): `AdamW` optimizer state.
- `config` (`dict`): CLI arguments used to instantiate the matching network architecture automatically on `--resume`, `Chess.evaluate`, `Chess.play`, and `MCTS.evaluate`.
- Chess checkpoints additionally store `total_games`, and when `--ema-decay > 0` is used, `ema_model` and `ema_updates`.

### Replay Snapshots (`.replay.pt`)

`Chess/train.py` writes `FlatReplayBuffer` snapshots (`format: "flat_v1"`) containing half-precision board tensors (`obs`), compact legal action indices (`legal_idx`), visit probabilities (`legal_prob`), legal counts (`legal_len`), outcomes (`values`), and sample weights (`weights`). Because full-game `119x8x8` float16 replay buffers quickly reach hundreds of megabytes, `*.replay.pt` is excluded in `.gitignore`.

### Reading `train_chess.log`

Each line records iteration throughput and game outcomes:
- `W/D/B`: White wins / Draws / Black wins for that iteration.
- `trunc`: games hitting `--max-plies`.
- `replay` / `steps`: current buffer size and optimizer steps executed.
- `loss`, `policy`, `value`: mean batch losses.
- `sp_sec`, `tr_sec`, `total_sec`: self-play, training, and wall-clock iteration times.

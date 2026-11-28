# `checkpoints/` — Saved Models & Logs

> **TL;DR**
> Pre-existing Chess AlphaZero checkpoints, training logs, and Stockfish 17.1 gauntlet metrics. Ready to play, evaluate, or resume training right away.
>
> ```bash
> # Play against the best available Chess checkpoint in the Chess.com-style UI
> ./eval/play.sh
>
> # Or run the Stockfish Elo gauntlet
> ./eval/stockfish_gauntlet.sh
> ```

---

## What's in This Directory

| File | Description | Tracked on GitHub? |
| :--- | :--- | :--- |
| `chess_h100_v2.pt` | H100 `ChessNetwork` checkpoint (`192` channels, `15` blocks, SE+BN+ConvPolicy+WDL+EMA, iter `49`, `13,720` games, ~174 MB) | No (`.gitignore`d; >100 MB GitHub limit) |
| `chess_pretrained_192x15_v2.pt` | Stage-1 supervised PGN pretrained checkpoint (`192` channels, `15` blocks, 800k positions, ~131 MB) | No (`.gitignore`d; >100 MB GitHub limit) |
| `chess_rtx4050.pt` | Starter Chess `ChessNetwork` checkpoint (`96` channels, `8` blocks, iteration `15`, `480` self-play games, ~24 MB) | Yes |
| `chess_rtx4050.replay.pt` | `FlatReplayBuffer` snapshot (`52,010` samples at iteration 15, ~804 MB) | No (`.gitignore`d; >100 MB GitHub limit) |
| `stockfish_gauntlet.log` | W/D/L benchmark log for `chess_h100_v2.pt` (`sims=1024`) vs Stockfish 17.1 (`700–1500` Elo) | Yes |
| `stockfish_gauntlet.json` | Structured JSON metrics from the Stockfish 17.1 gauntlet | Yes |
| `train_chess.log` | Sample unbuffered training log from the 15-iteration RTX 4050 Chess run | Yes |

---

## How to Use

### Chess Checkpoints (`chess_h100_v2.pt` / `chess_rtx4050.pt`)

```bash
# Play interactively in the Chess.com-style UI (auto-prefers chess_h100_v2.pt if present)
./eval/play.sh

# Evaluate against greedy material baseline (or random / uci)
python3 -m Chess.evaluate --checkpoint checkpoints/chess_rtx4050.pt --opponent greedy --games 20

# Resume RTX 4050 training (automatically loads chess_rtx4050.replay.pt if present locally)
./train_chess.sh
```

---

## Technical Details

### Checkpoint Format (`.pt`)

`Chess/train.py` and `Chess/pretrain.py` save standard PyTorch dictionaries (load with `torch.load(path, map_location=..., weights_only=False)`):
- `iteration` (`int`): last completed training iteration (`0` for supervised pretraining).
- `total_games` (`int`): cumulative self-play games completed.
- `model` (`state_dict`): network weights.
- `ema_model` / `ema_updates`: exponential moving average shadow weights when `--ema-decay > 0` is used.
- `optimizer` (`state_dict`): `AdamW` optimizer state.
- `config` (`dict`): CLI arguments used to instantiate the matching `ChessNetwork` architecture automatically on `--resume`, `Chess.evaluate`, `Chess.play`, `eval.play`, and `eval.stockfish_gauntlet`.

### Replay Snapshots (`.replay.pt`)

`Chess/train.py` writes `FlatReplayBuffer` snapshots (`format: "flat_v1"`) containing half-precision board tensors (`obs`), compact legal action indices (`legal_idx`), visit probabilities (`legal_prob`), legal counts (`legal_len`), outcomes (`values`), and sample weights (`weights`). Because full-game `119x8x8` float16 replay buffers quickly reach hundreds of megabytes, `*.replay.pt` is excluded in `.gitignore`.

### Reading `train_chess.log`

Each line records iteration throughput and game outcomes:
- `W/D/B`: White wins / Draws / Black wins for that iteration.
- `trunc`: games hitting `--max-plies`.
- `replay` / `steps`: current buffer size and optimizer steps executed.
- `loss`, `policy`, `value`: mean batch losses.
- `sp_sec`, `tr_sec`, `total_sec`: self-play, training, and wall-clock iteration times.

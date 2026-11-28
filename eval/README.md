# `eval/` — Chess.com-Style Interactive Evaluation UI

> **TL;DR**
> Opens a Chess.com-inspired Pygame window where you play against a trained AlphaZero Chess checkpoint powered by MCTS, complete with an evaluation bar, drag-and-drop moves, SAN move history, and live MCTS policy breakdown.
>
> ```bash
> # Launch from the repository root
> ./eval/play.sh
>
> # Or run directly with custom checkpoint / color / simulation count
> python3 -m eval.play --checkpoint checkpoints/chess_rtx4050.pt --color white --simulations 128
> ```

---

## What's in This Directory

| File | Description |
| :--- | :--- |
| `__init__.py` | Package exports (`ChessComUI`, `build_piece_sprites`, `run_gui`) |
| `play.py` | CLI entry point (`python3 -m eval.play` or `python3 eval/play.py`) |
| `play.sh` | Convenience bash launcher forwarding extra CLI flags (`"$@"`) |
| `stockfish_gauntlet.py` | Batched Stockfish Elo gauntlet (`700` to `1500` in steps of `100`, `16` games/level at `1024` sims) with W/D/L logging |
| `stockfish_gauntlet.sh` | Convenience bash launcher for the Stockfish gauntlet |
| `ui.py` | Chess.com-styled Pygame GUI, background MCTS thread, eval bar, move list, and controls |
| `pieces.py` | Pure-Pygame 4x-supersampled Staunton chess piece sprites (no external image assets required) |

---

## How to Run & Use

### 1. Launch the GUI

From the repository root:

```bash
# Default: auto-prefers checkpoints/chess_h100_v2.pt (else chess_rtx4050.pt) at 256 MCTS sims
./eval/play.sh

# Point directly to an 8hr H100 checkpoint stored elsewhere
python3 -m eval.play --checkpoint /path/to/chess_h100_v2.pt --color white --simulations 256
```

Common CLI flags:
- `--checkpoint <path>`: trained Chess `.pt` checkpoint (defaults to `checkpoints/chess_h100_v2.pt` when present, falling back to `checkpoints/chess_rtx4050.pt`).
- `--color white|black|random`: choose your side (default `white`).
- `--simulations <int>`: MCTS rollouts per AI move (default `128`; adjustable live in the UI from `16` to `1024`).
- `--temperature <float>`: move sampling temperature (`0.0` picks the most-visited MCTS move deterministically).
- `--no-ema`: use raw `model` weights even if `ema_model` exists in the checkpoint.
- `--bf16` / `--channels-last` / `--device cuda|cpu`: inference precision and device options.
- `--board-size <px>`: board width/height in pixels (default `640`, rounded down to a multiple of 8).

### 2. Controls & Shortcuts

- **Move pieces**: click-to-move or drag-and-drop. Legal moves show translucent dots (quiet moves) or rings (captures); pawn promotions open a vertical 4-piece picker over the target file.
- **Sidebar buttons**:
  - `New Game` (`N` key): reset to the starting position.
  - `Play Black` / `Play White`: switch sides and start a fresh game.
  - `Undo Move` (`Z` or `U` key): step back to your previous turn (cancels in-flight MCTS if thinking).
  - `Flip Board` (`F` key): flip board and evaluation bar orientation.
  - `MCTS Sims − / +`: tune search strength between games or moves (`16` to `1024`).
- **Move list**: scroll with the mouse wheel when a game grows past 10 full moves.

### 3. Stockfish Elo Gauntlet (`stockfish_gauntlet.py`)

Requires a UCI `stockfish` binary installed (e.g. `sudo apt install -y stockfish`). Plays `16` games per Elo level (`700` to `1500` in steps of `100`) at `1024` MCTS simulations using batched GPU MCTS (`--concurrent-games 16`) with subtree reuse, logging MCTS `W/D/L` to `checkpoints/stockfish_gauntlet.log` and `checkpoints/stockfish_gauntlet.json`:

```bash
./eval/stockfish_gauntlet.sh
```

> **Note:** Stockfish 17 clamps native `UCI_Elo` to `[1320, 3190]`. Levels `1400` and `1500` use native `UCI_Elo`; levels `700..1300` automatically use `--subfloor-mode calibrated` (`Skill Level` + node/depth cap + calibrated noise) instead of silently falling back to full strength. Recorded results for `chess_h100_v2.pt` (`iter=49`, `1024` sims) are saved in [`checkpoints/stockfish_gauntlet.log`](../checkpoints/stockfish_gauntlet.log) and summarized in the root [README](../README.md#stockfish-171-benchmark-chess_h100_v2pt-1024-mcts-sims).

---

## Technical Details

### Visual & UX Design
- **Color system**: Dark UI palette (`#302E2B` background, `#262421` sidebar, `#81B64C` primary buttons) paired with the classic Chess.com green board (`#EEEED2` light squares, `#769656` dark squares, `#F6F669`/`#BACA44` last-move & selection highlights) and inside-square rank/file labels.
- **Staunton Sprites (`pieces.py`)**: Each piece (`p`, `n`, `b`, `r`, `q`, `k`) for both colors is drawn onto a `256x256` alpha surface with drop shadows, shading, and outlines, then downsampled via `pygame.transform.smoothscale` to both square size and `22px` captured-material icons.

### MCTS Integration (`ui.py`)
- **Non-blocking search**: `Chess.engine.MCTS.search(..., add_root_noise=False)` runs on a background daemon thread with a generation counter (`_search_gen`) so the Pygame loop stays at 60 FPS and stale searches from `Undo` or `New Game` are cleanly discarded.
- **Evaluation Bar & Policy Breakdown**: Displays the MCTS root Q-value from White's perspective (`[-1.00, +1.00]`, or `#` on checkmate) with smooth bar animation, alongside the top 3 candidate moves (`SAN`, visit share bar, and White-perspective Q-value).
- **Checkpoint compatibility**: Uses `Chess.evaluate.load_network`, automatically matching `channels`, `blocks`, `se`, `bn`, `conv_policy`, and `wdl` settings stored in the checkpoint's `config`.

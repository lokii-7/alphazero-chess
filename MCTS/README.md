# `MCTS/` — Compact AlphaZero for Go

> **TL;DR**
> A minimal, readable PyTorch AlphaZero implementation for Go (default 5x5) designed so the entire game, network, PUCT search, and training loop are easy to read and modify.
>
> ```bash
> # Train a 5x5 Go agent
> python3 -m MCTS.train --board-size 5 --iterations 20 --games-per-iteration 8 --simulations 32
>
> # Watch the trained model play itself and benchmark vs. a random player
> python3 -m MCTS.evaluate --checkpoint checkpoints/go_5x5_decent.pt --games 1 --baseline-games 8
> ```

---

## What's in This Directory

| File | Description |
| :--- | :--- |
| `__init__.py` | Exports `GoState`, `MCTS`, `Network`, `Node`, and `self_play_game` |
| `code.py` | Self-contained Go rules (`GoState`), ResNet (`Network`), PUCT tree search (`Node`, `MCTS`), and `self_play_game` |
| `train.py` | CLI self-play training loop with replay buffer, gradient clipping, and checkpoint saving/resuming |
| `evaluate.py` | Terminal board viewer (`X` = Black, `O` = White) for live self-play plus random-player baseline scoring |

---

## How to Run & Use

Always run commands from the **repository root** using `-m`:

### 1. Train (`train.py`)

```bash
python3 -m MCTS.train \
  --board-size 5 \
  --hidden-channels 32 \
  --num-blocks 2 \
  --iterations 20 \
  --games-per-iteration 8 \
  --simulations 32 \
  --checkpoint checkpoints/go_5x5_decent.pt
```

To resume from an existing checkpoint (automatically restores `board_size`, `hidden_channels`, `num_blocks`, and optimizer state):

```bash
python3 -m MCTS.train --resume checkpoints/go_5x5_decent.pt --iterations 10
```

> **Why `-m MCTS.train`?** `code.py` shares a name with Python's standard-library `code` module. Running as a package (`-m MCTS.train`) avoids shadowing stdlib `code`, and `train.py` also strips `MCTS/` from `sys.path` if launched directly.

### 2. Evaluate & Watch (`evaluate.py`)

```bash
python3 -m MCTS.evaluate \
  --checkpoint checkpoints/go_5x5_decent.pt \
  --games 1 \
  --baseline-games 8 \
  --simulations 128 \
  --delay 0.35
```

Pass `--no-clear` if you want every move frame preserved in terminal scrollback.

### 3. Python API

```python
from MCTS import GoState, MCTS, Network, self_play_game

net = Network(board_size=5, hidden_channels=32, num_blocks=2)
samples = self_play_game(net, board_size=5, simulations=32)

state = GoState.initial(board_size=5, komi=6.5)
root = MCTS(net, simulations=64).search(state, add_root_noise=False)
```

---

## Technical Details

### Game Environment (`GoState`)
- Immutable, hashable frozen dataclass supporting any `board_size >= 2` (default `5`, action space `board_size^2 + 1` where the last index is `pass`).
- Enforces captures, forbids suicide moves, uses simple-ko (`previous_board` comparison), ends on two consecutive passes, and evaluates area scoring with configurable `--komi` (default `6.5`).
- **Input encoding (`5 x board_size x board_size`)**:
  1. Current player's stones
  2. Opponent's stones
  3. Current player's stones on the previous board
  4. Opponent's stones on the previous board
  5. Constant ones plane

### Neural Network & Search (`Network`, `MCTS`)
- **Network**: 3x3 stem + `num_blocks` residual blocks (`BatchNorm2d` + `ReLU`) + 1x1 conv policy head (`board_size^2 + 1` logits) + scalar `tanh` value head.
- **MCTS**: Standard PUCT selection (`c_puct = 1.5`), illegal-move masking at expansion, and optional root Dirichlet noise (`alpha = 0.3`, `exploration_fraction = 0.25`) during self-play.
- **Training**: Samples uniform mini-batches from a `deque` replay buffer (`--replay-size`), optimizes cross-entropy policy loss + MSE value loss with `AdamW`, and clips gradients at norm `5.0`.

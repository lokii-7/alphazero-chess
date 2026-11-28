"""Command-line self-play training for the compact Go AlphaZero example.

Start a small run from the repository root with:

    python3 -m MCTS.train --board-size 5 --iterations 10 \
        --games-per-iteration 8 --simulations 100

The defaults are intentionally modest. More simulations and self-play games
usually improve the signal, but also increase runtime substantially.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import deque
from pathlib import Path
from typing import Deque, List, Sequence, Tuple

# ``code.py`` has the requested filename, but it also matches Python's standard
# library module name. Remove the MCTS directory from the import path when this
# file is launched directly, so PyTorch cannot accidentally import our module as
# the standard library ``code`` module.
if __package__ in (None, ""):
    _package_dir = Path(__file__).resolve().parent
    _project_dir = _package_dir.parent
    sys.path[:] = [entry for entry in sys.path if entry not in ("", str(_package_dir))]
    sys.path.insert(0, str(_project_dir))

import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    from MCTS.code import Network, self_play_game
else:
    from .code import Network, self_play_game


Sample = Tuple[torch.Tensor, torch.Tensor, float]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_on_replay(
    network: Network,
    optimizer: torch.optim.Optimizer,
    replay: Sequence[Sample],
    device: torch.device,
    batch_size: int,
    steps: int,
) -> Tuple[float, float, float]:
    """Run gradient updates and return total, policy, and value losses."""
    if not replay:
        raise ValueError("replay buffer is empty")

    network.train()
    actual_batch_size = min(batch_size, len(replay))
    total_sum = policy_sum = value_sum = 0.0

    for _ in range(steps):
        batch = random.sample(replay, actual_batch_size)
        states = torch.stack([sample[0] for sample in batch]).to(device)
        target_policy = torch.stack([sample[1] for sample in batch]).to(device)
        target_value = torch.tensor(
            [sample[2] for sample in batch], dtype=torch.float32, device=device
        )

        policy_logits, value = network(states)
        policy_loss = -(target_policy * F.log_softmax(policy_logits, dim=1)).sum(dim=1).mean()
        value_loss = F.mse_loss(value, target_value)
        loss = policy_loss + value_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=5.0)
        optimizer.step()

        total_sum += float(loss.item())
        policy_sum += float(policy_loss.item())
        value_sum += float(value_loss.item())

    divisor = float(steps)
    return total_sum / divisor, policy_sum / divisor, value_sum / divisor


def save_checkpoint(
    path: Path,
    network: Network,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    torch.save(
        {
            "iteration": iteration,
            "model": network.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
        },
        path,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a small AlphaZero agent for Go")
    parser.add_argument("--board-size", type=int, default=5)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--games-per-iteration", type=int, default=8)
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--temperature-moves", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-moves", type=int, default=None)
    parser.add_argument("--replay-size", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--training-steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--komi", type=float, default=6.5)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/go_alphazero.pt"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--device", default=None, help="cpu, cuda, or leave unset for auto-detect")
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.board_size < 2:
        raise SystemExit("--board-size must be at least 2")
    if args.iterations < 1 or args.games_per_iteration < 1:
        raise SystemExit("--iterations and --games-per-iteration must be positive")
    if args.simulations < 1 or args.training_steps < 1 or args.batch_size < 1:
        raise SystemExit("--simulations, --training-steps, and --batch-size must be positive")

    set_seed(args.seed)
    device_name = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    network = Network(
        board_size=args.board_size,
        hidden_channels=args.hidden_channels,
        num_blocks=args.num_blocks,
    ).to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    start_iteration = 1

    if args.resume is not None:
        # The checkpoint is produced by this training script and contains the
        # optimizer state and primitive configuration metadata as well as weights.
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        ckpt_cfg = checkpoint.get("config", {})
        if ckpt_cfg:
            args.board_size = int(ckpt_cfg.get("board_size", args.board_size))
            args.hidden_channels = int(ckpt_cfg.get("hidden_channels", args.hidden_channels))
            args.num_blocks = int(ckpt_cfg.get("num_blocks", args.num_blocks))
            network = Network(
                board_size=args.board_size,
                hidden_channels=args.hidden_channels,
                num_blocks=args.num_blocks,
            ).to(device)
            optimizer = torch.optim.AdamW(
                network.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
            )
        network.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_iteration = int(checkpoint.get("iteration", 0)) + 1
        print(f"resumed from {args.resume} at iteration {start_iteration}")

    replay: Deque[Sample] = deque(maxlen=args.replay_size)
    print(f"device={device} board={args.board_size} action_size={network.action_size}")

    for iteration in range(start_iteration, start_iteration + args.iterations):
        network.eval()
        games_samples = 0
        for _ in range(args.games_per_iteration):
            game = self_play_game(
                network,
                board_size=args.board_size,
                simulations=args.simulations,
                temperature_moves=args.temperature_moves,
                temperature=args.temperature,
                device=device,
                komi=args.komi,
                max_moves=args.max_moves,
            )
            replay.extend(game)
            games_samples += len(game)

        total, policy, value = train_on_replay(
            network,
            optimizer,
            replay,
            device=device,
            batch_size=args.batch_size,
            steps=args.training_steps,
        )
        save_checkpoint(args.checkpoint, network, optimizer, iteration, args)
        print(
            f"iteration={iteration} games={args.games_per_iteration} "
            f"new_samples={games_samples} replay={len(replay)} "
            f"loss={total:.4f} policy={policy:.4f} value={value:.4f} "
            f"checkpoint={args.checkpoint}"
        )


if __name__ == "__main__":
    main()

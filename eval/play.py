"""Launch the Chess.com-style interactive human-vs-AlphaZero MCTS GUI."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Allow launching directly via ``python3 eval/play.py`` as well as ``python3 -m eval.play``.
if __package__ in (None, ""):
    _project_root = Path(__file__).resolve().parent.parent
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))

from eval.ui import run_gui


DEFAULT_CHECKPOINTS = (
    Path("checkpoints/chess_h100_v2.pt"),
    Path("checkpoints/chess_h100.pt"),
    Path("checkpoints/chess_rtx4050.pt"),
)


def resolve_default_checkpoint(explicit: Path | None) -> Path:
    """Use ``explicit`` if given; otherwise prefer H100 weights and fall back to RTX 4050."""
    if explicit is not None:
        return explicit
    for candidate in DEFAULT_CHECKPOINTS:
        if candidate.exists():
            return candidate
    return DEFAULT_CHECKPOINTS[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Play human vs. trained AlphaZero Chess policy (MCTS) in a Chess.com-style UI"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="path to trained Chess AlphaZero checkpoint (defaults to checkpoints/chess_h100_v2.pt if present, else chess_rtx4050.pt)",
    )
    parser.add_argument(
        "--color",
        choices=("white", "black", "random"),
        default="white",
        help="human player color",
    )
    parser.add_argument("--simulations", type=int, default=128, help="MCTS simulations per AI move")
    parser.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (0 = greedy best)")
    parser.add_argument("--fpu-reduction", type=float, default=0.25, help="MCTS First Play Urgency reduction")
    parser.add_argument("--no-ema", action="store_true", help="use raw model weights instead of ema_model")
    parser.add_argument("--bf16", action="store_true", help="use bfloat16 autocast on CUDA")
    parser.add_argument("--channels-last", action="store_true", help="use channels_last layout on CUDA")
    parser.add_argument("--board-size", type=int, default=640, help="board pixel width/height (rounded to 8x)")
    parser.add_argument("--device", default=None, help="cuda, cpu, or auto-detect")
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    checkpoint = resolve_default_checkpoint(args.checkpoint)
    if args.checkpoint is None and "h100" not in checkpoint.name.lower():
        print(
            f"[eval] Note: no H100 checkpoint found in checkpoints/ (expected chess_h100_v2.pt); "
            f"falling back to {checkpoint}. Pass --checkpoint /path/to/chess_h100_v2.pt to use the 8hr model.",
            flush=True,
        )
    run_gui(
        checkpoint=checkpoint,
        color=args.color,
        simulations=args.simulations,
        temperature=args.temperature,
        fpu_reduction=args.fpu_reduction,
        use_ema=not args.no_ema,
        bf16=args.bf16,
        channels_last=args.channels_last,
        board_size=args.board_size,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

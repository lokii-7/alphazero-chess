"""Evaluate a trained Chess AlphaZero checkpoint against baselines or another checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
from typing import Callable, Optional, Tuple

import chess
import chess.engine
import torch

from .engine import ChessNetwork, ChessState, MCTS


_PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.25,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}


def load_network(path: Path, device: torch.device, use_ema: bool = False) -> Tuple[ChessNetwork, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = dict(checkpoint.get("config", {}))
    config["_iteration"] = checkpoint.get("iteration", "unknown")
    config["_total_games"] = checkpoint.get("total_games", "unknown")
    net = ChessNetwork(
        channels=int(config.get("channels", 64)),
        blocks=int(config.get("blocks", 5)),
        use_se=bool(config.get("se", config.get("use_se", False))),
        use_bn=bool(config.get("bn", config.get("use_bn", False))),
        conv_policy=bool(config.get("conv_policy", False)),
        wdl_value=bool(config.get("wdl", config.get("wdl_value", False))),
    ).to(device)
    state = checkpoint["ema_model"] if (use_ema and "ema_model" in checkpoint) else checkpoint["model"]
    net.load_state_dict(state)
    net.eval()
    return net, config


def greedy_material_move(board: chess.Board, rng: random.Random) -> chess.Move:
    """Simple 1-ply material + mate-in-1 + slight center/capture heuristic baseline."""
    best_score = -1e9
    best_moves = []
    turn = board.turn
    for move in board.legal_moves:
        board.push(move)
        if board.is_checkmate():
            board.pop()
            return move
        score = 0.0
        if board.is_stalemate() or board.is_insufficient_material():
            score = 0.0
        else:
            for pt, val in _PIECE_VALUES.items():
                score += val * (len(board.pieces(pt, turn)) - len(board.pieces(pt, not turn)))
            if board.is_check():
                score += 0.15
        board.pop()
        if score > best_score + 1e-6:
            best_score = score
            best_moves = [move]
        elif abs(score - best_score) <= 1e-6:
            best_moves.append(move)
    return rng.choice(best_moves)


def play_match(
    model_search: MCTS,
    opponent_fn: Callable[[ChessState], chess.Move],
    games: int,
    max_plies: int,
) -> Tuple[int, int, int]:
    wins = draws = losses = 0
    for game_idx in range(games):
        model_color = chess.WHITE if game_idx % 2 == 0 else chess.BLACK
        state = ChessState.initial()
        ply = 0
        while not state.terminal and ply < max_plies:
            if state.current_player == model_color:
                root = model_search.search(state, add_root_noise=False)
                legal, probs = root.visit_probs_compact(0.0)
                best_idx = max(range(len(probs)), key=probs.__getitem__)
                state = state.apply(legal[best_idx])
            else:
                move = opponent_fn(state)
                state = state.apply_move(move)
            ply += 1
        outcome = state.outcome_for(model_color)
        if outcome > 0:
            wins += 1
        elif outcome < 0:
            losses += 1
        else:
            draws += 1
    return wins, draws, losses


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a Chess AlphaZero checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/chess_rtx4050.pt"))
    parser.add_argument("--opponent", choices=("random", "greedy", "checkpoint", "uci"), default="greedy")
    parser.add_argument("--opponent-checkpoint", type=Path, default=None)
    parser.add_argument("--uci-engine", type=str, default=None, help="path to UCI engine binary (e.g. stockfish)")
    parser.add_argument("--uci-elo", type=int, default=1320, help="UCI_Elo limit if supported by engine")
    parser.add_argument("--uci-time", type=float, default=0.05, help="seconds per UCI move")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--fpu-reduction", type=float, default=0.25)
    parser.add_argument("--max-plies", type=int, default=250)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--use-ema", action="store_true", help="evaluate ema_model weights if present in checkpoint")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp and args.bf16) else torch.float16
    use_channels_last = args.channels_last and device.type == "cuda"
    net, cfg = load_network(args.checkpoint, device, use_ema=args.use_ema)
    if use_channels_last:
        net = net.to(memory_format=torch.channels_last)
    model_search = MCTS(
        net,
        simulations=args.simulations,
        device=device,
        fpu_reduction=args.fpu_reduction,
        amp=amp,
        amp_dtype=amp_dtype,
        channels_last=use_channels_last,
    )
    print(
        f"loaded={args.checkpoint} iter={cfg.get('_iteration')} total_games={cfg.get('_total_games')} "
        f"channels={net.channels} blocks={net.blocks} sims={args.simulations} device={device}",
        flush=True,
    )

    rng = random.Random(args.seed)
    uci_proc: Optional[chess.engine.SimpleEngine] = None
    try:
        if args.opponent == "random":
            opp_fn = lambda st: rng.choice(list(st.board.legal_moves))
        elif args.opponent == "greedy":
            opp_fn = lambda st: greedy_material_move(st.board, rng)
        elif args.opponent == "checkpoint":
            if args.opponent_checkpoint is None or not args.opponent_checkpoint.exists():
                raise SystemExit("--opponent-checkpoint must exist when --opponent checkpoint is selected")
            opp_net, _ = load_network(args.opponent_checkpoint, device)
            if use_channels_last:
                opp_net = opp_net.to(memory_format=torch.channels_last)
            opp_search = MCTS(
                opp_net,
                simulations=args.simulations,
                device=device,
                fpu_reduction=args.fpu_reduction,
                amp=amp,
                amp_dtype=amp_dtype,
                channels_last=use_channels_last,
            )

            def opp_fn(st: ChessState) -> chess.Move:
                r = opp_search.search(st, add_root_noise=False)
                legal, probs = r.visit_probs_compact(0.0)
                best_idx = max(range(len(probs)), key=probs.__getitem__)
                from .engine import MoveEncoder
                return MoveEncoder.decode(legal[best_idx], st.board)
        else:
            if not args.uci_engine:
                raise SystemExit("--uci-engine path is required when --opponent uci")
            uci_proc = chess.engine.SimpleEngine.popen_uci(args.uci_engine)
            try:
                uci_proc.configure({"UCI_LimitStrength": True, "UCI_Elo": args.uci_elo})
            except chess.engine.EngineError:
                pass
            opp_fn = lambda st: uci_proc.play(st.board, chess.engine.Limit(time=args.uci_time)).move  # type: ignore[arg-type]

        wins, draws, losses = play_match(model_search, opp_fn, args.games, args.max_plies)
        score = (wins + 0.5 * draws) / max(1, args.games)
        print(f"vs {args.opponent} ({args.games} games): W/D/L = {wins}/{draws}/{losses}  score={score:.3f}", flush=True)
    finally:
        if uci_proc is not None:
            uci_proc.quit()


if __name__ == "__main__":
    main()

"""Watch a trained Go model play and run simple baseline evaluations.

From the repository root:

    python3 -m MCTS.evaluate \
        --checkpoint checkpoints/go_5x5_decent.pt \
        --games 2 --baseline-games 6 --simulations 32 --delay 0.35

The live game uses the same model for both players. The baseline evaluation
then measures the model as Black and White against a uniformly random legal
player. This is a sanity check, not a formal strength rating.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch

from .code import BLACK, WHITE, GoState, MCTS, Network, visit_count_to_prob


@dataclass
class GameResult:
    winner: int
    moves: int
    model_player: Optional[int] = None

    @property
    def model_outcome(self) -> Optional[float]:
        if self.model_player is None or self.winner == 0:
            return 0.0 if self.model_player is not None else None
        return 1.0 if self.winner == self.model_player else -1.0


def action_name(state: GoState, action: int) -> str:
    if action == state.pass_action:
        return "pass"
    row, col = divmod(action, state.board_size)
    return f"{chr(ord('A') + col)}{state.board_size - row}"


def render_board(state: GoState, last_action: Optional[int] = None) -> str:
    size = state.board_size
    lines = []
    columns = " ".join(chr(ord("A") + col) for col in range(size))
    lines.append(f"    {columns}")
    for row in range(size):
        stones = []
        for col in range(size):
            point = state.board[row * size + col]
            stone = "X" if point == BLACK else "O" if point == WHITE else "."
            if last_action == row * size + col:
                stone = f"[{stone}]"
            else:
                stone = f" {stone} "
            stones.append(stone)
        lines.append(f"{size - row:>2} " + "".join(stones) + f" {size - row}")
    lines.append(f"    {columns}")
    lines.append("    X = Black    O = White    . = empty")
    return "\n".join(lines)


def clear_terminal() -> None:
    sys.stdout.write("\033[2J\033[H")


def format_top_moves(
    state: GoState, root, limit: int = 3
) -> str:
    if root.n_i is None or root.q is None:
        return ""
    legal = state.legal_actions()
    ranked = sorted(legal, key=lambda action: float(root.n_i[action]), reverse=True)[:limit]
    return ", ".join(
        f"{action_name(state, action)}:{int(root.n_i[action])}"
        for action in ranked
    )


def model_move(
    state: GoState,
    searcher: MCTS,
    temperature: float = 0.0,
) -> Tuple[int, object, float]:
    root = searcher.search(state, add_root_noise=False)
    if root.n_i is None:
        raise RuntimeError("MCTS returned an unexpanded root")
    pi = visit_count_to_prob(root.n_i, temperature, state.legal_actions())
    action = int(torch.argmax(pi).item())
    root_value = float(root.q[action].item()) if root.q is not None else 0.0
    return action, root, root_value


def finish_if_needed(state: GoState) -> GoState:
    while not state.terminal:
        state = state.apply(state.pass_action)
    return state


def play_game(
    network: Network,
    board_size: int,
    simulations: int,
    model_players: Sequence[int],
    delay: float = 0.0,
    clear: bool = True,
    max_moves: int = 30,
    game_label: str = "game",
    seed: Optional[int] = None,
) -> GameResult:
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)

    state = GoState.initial(board_size=board_size)
    searcher = MCTS(network, simulations=simulations, device=next(network.parameters()).device)
    model_players = tuple(model_players)
    move_number = 0
    last_action: Optional[int] = None

    while not state.terminal and move_number < max_moves:
        is_model_turn = state.current_player in model_players
        if is_model_turn:
            action, root, root_value = model_move(state, searcher)
            top_moves = format_top_moves(state, root)
            method = "model"
        else:
            legal = state.legal_actions()
            action = random.choice(legal)
            root_value = 0.0
            top_moves = "random legal move"
            method = "random"

        if clear:
            clear_terminal()
        player_name = "Black" if state.current_player == BLACK else "White"
        print(f"{game_label} | move {move_number + 1} | {player_name} ({method})")
        print(render_board(state, last_action))
        print(
            f"action={action_name(state, action)}  "
            f"root_value={root_value:+.3f}  top_visits={top_moves}",
            flush=True,
        )

        state = state.apply(action)
        last_action = action
        move_number += 1
        if delay > 0:
            time.sleep(delay)

    state = finish_if_needed(state)
    if clear:
        clear_terminal()
    print(f"{game_label} | final position | winner={'Black' if state.winner == BLACK else 'White' if state.winner == WHITE else 'draw'}")
    print(render_board(state, last_action))
    print(f"moves={move_number} komi={state.komi}\n", flush=True)
    return GameResult(state.winner or 0, move_number)


def play_model_vs_random(
    network: Network,
    board_size: int,
    simulations: int,
    model_player: int,
    max_moves: int,
    seed: int,
) -> GameResult:
    state = GoState.initial(board_size=board_size)
    searcher = MCTS(network, simulations=simulations, device=next(network.parameters()).device)
    move_number = 0
    random.seed(seed)
    torch.manual_seed(seed)

    while not state.terminal and move_number < max_moves:
        if state.current_player == model_player:
            action, _, _ = model_move(state, searcher)
        else:
            action = random.choice(state.legal_actions())
        state = state.apply(action)
        move_number += 1

    state = finish_if_needed(state)
    return GameResult(state.winner or 0, move_number, model_player)


def summarize_baseline(results: Sequence[GameResult]) -> None:
    wins = sum(result.model_outcome == 1.0 for result in results)
    draws = sum(result.model_outcome == 0.0 for result in results)
    losses = sum(result.model_outcome == -1.0 for result in results)
    decisive = wins + losses
    score = (wins + 0.5 * draws) / len(results) if results else 0.0
    average_moves = sum(result.moves for result in results) / len(results) if results else 0.0
    print("Model vs random evaluation")
    print(f"  games: {len(results)}")
    print(f"  wins/draws/losses: {wins}/{draws}/{losses}")
    print(f"  score (win=1, draw=0.5): {score:.3f}")
    print(f"  decisive win rate: {wins / decisive:.3f}" if decisive else "  decisive win rate: n/a")
    print(f"  average moves: {average_moves:.1f}")


def load_model(checkpoint_path: Path, device: torch.device) -> Tuple[Network, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = dict(checkpoint.get("config", {}))
    config["_saved_iteration"] = checkpoint.get("iteration", "unknown")
    network = Network(
        board_size=int(config.get("board_size", 5)),
        hidden_channels=int(config.get("hidden_channels", 64)),
        num_blocks=int(config.get("num_blocks", 4)),
    ).to(device)
    network.load_state_dict(checkpoint["model"])
    network.eval()
    return network, config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Watch and evaluate a trained AlphaZero Go model")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/go_5x5_decent.pt"))
    parser.add_argument("--games", type=int, default=1, help="live model-vs-model games")
    parser.add_argument("--baseline-games", type=int, default=6)
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--delay", type=float, default=0.35, help="seconds between live moves")
    parser.add_argument("--max-moves", type=int, default=30)
    parser.add_argument("--no-clear", action="store_true", help="keep every board frame in terminal output")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=19)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.games < 1 or args.baseline_games < 0 or args.simulations < 1:
        raise SystemExit("games and simulations must be positive; baseline-games cannot be negative")
    if not args.checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    network, config = load_model(args.checkpoint, device)
    board_size = int(config.get("board_size", network.board_size))
    print(
        f"loaded={args.checkpoint} saved_iteration={config.get('_saved_iteration')} "
        f"device={device} board={board_size} simulations={args.simulations}",
        flush=True,
    )
    print("Live self-play: the same trained model controls Black and White.\n", flush=True)
    time.sleep(1.0)

    self_play_results: List[GameResult] = []
    for game_index in range(args.games):
        self_play_results.append(
            play_game(
                network,
                board_size=board_size,
                simulations=args.simulations,
                model_players=(BLACK, WHITE),
                delay=args.delay,
                clear=not args.no_clear,
                max_moves=args.max_moves,
                game_label=f"self-play {game_index + 1}/{args.games}",
                seed=args.seed + game_index,
            )
        )

    black_wins = sum(result.winner == BLACK for result in self_play_results)
    white_wins = sum(result.winner == WHITE for result in self_play_results)
    draws = len(self_play_results) - black_wins - white_wins
    print("Self-play summary")
    print(f"  games: {len(self_play_results)}")
    print(f"  black wins/white wins/draws: {black_wins}/{white_wins}/{draws}")
    print(
        f"  average moves: {sum(result.moves for result in self_play_results) / len(self_play_results):.1f}\n"
    )

    if args.baseline_games:
        baseline_results = []
        for index in range(args.baseline_games):
            model_player = BLACK if index % 2 == 0 else WHITE
            baseline_results.append(
                play_model_vs_random(
                    network,
                    board_size=board_size,
                    simulations=args.simulations,
                    model_player=model_player,
                    max_moves=args.max_moves,
                    seed=args.seed + 100 + index,
                )
            )
        summarize_baseline(baseline_results)


if __name__ == "__main__":
    main()

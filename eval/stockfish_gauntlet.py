"""Run a batched Stockfish Elo gauntlet (700..1500) against an AlphaZero Chess checkpoint."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chess
import chess.engine
import torch

# Allow launching directly via ``python3 eval/stockfish_gauntlet.py``.
if __package__ in (None, ""):
    _project_root = Path(__file__).resolve().parent.parent
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))

from Chess.engine import ChessState, MCTS, MoveEncoder, Node
from Chess.evaluate import load_network
from eval.play import resolve_default_checkpoint


@dataclass
class LevelSpec:
    target_elo: int
    mode: str
    uci_elo: Optional[int]
    skill_level: Optional[int]
    limit_nodes: Optional[int]
    limit_depth: Optional[int]
    random_move_prob: float


# Calibration for engines (like Stockfish 17) whose native UCI_Elo floor is 1320.
_SUBFLOOR_CALIBRATION: Dict[int, Tuple[int, Optional[int], Optional[int], float]] = {
    700: (0, 1, 20, 0.40),
    800: (0, 1, 35, 0.30),
    900: (0, 1, 60, 0.22),
    1000: (0, 2, 120, 0.14),
    1100: (1, 2, 250, 0.08),
    1200: (2, 3, 500, 0.03),
    1300: (3, 4, 1000, 0.00),
}


def build_level_spec(
    target_elo: int,
    uci_elo_min: Optional[int],
    uci_elo_max: Optional[int],
    has_skill_level: bool,
    subfloor_mode: str = "calibrated",
) -> LevelSpec:
    """Resolve how to configure the UCI engine for ``target_elo``."""
    if uci_elo_min is not None and target_elo >= uci_elo_min:
        clamped = min(target_elo, uci_elo_max) if uci_elo_max is not None else target_elo
        return LevelSpec(
            target_elo=target_elo,
            mode="native_uci_elo",
            uci_elo=clamped,
            skill_level=None,
            limit_nodes=None,
            limit_depth=None,
            random_move_prob=0.0,
        )

    if subfloor_mode == "clamp-uci" and uci_elo_min is not None:
        return LevelSpec(
            target_elo=target_elo,
            mode="clamped_uci_elo",
            uci_elo=uci_elo_min,
            skill_level=None,
            limit_nodes=None,
            limit_depth=None,
            random_move_prob=0.0,
        )

    # Sub-floor fallback: Stockfish UCI_Elo cannot go below 1320.
    nearest = min(_SUBFLOOR_CALIBRATION, key=lambda k: abs(k - target_elo))
    skill, depth, nodes, rand_p = _SUBFLOOR_CALIBRATION[nearest]
    if subfloor_mode == "skill-only":
        rand_p = 0.0
        depth = None
        nodes = None
    return LevelSpec(
        target_elo=target_elo,
        mode=f"subfloor_{subfloor_mode}",
        uci_elo=None,
        skill_level=skill if has_skill_level else None,
        limit_nodes=nodes,
        limit_depth=depth,
        random_move_prob=rand_p,
    )


def configure_uci_for_level(engine: chess.engine.SimpleEngine, spec: LevelSpec) -> None:
    """Apply UCI options for ``spec`` cleanly without silently swallowing failures."""
    opts: Dict[str, Any] = {}
    if spec.uci_elo is not None:
        if "UCI_LimitStrength" in engine.options:
            opts["UCI_LimitStrength"] = True
        if "UCI_Elo" in engine.options:
            opts["UCI_Elo"] = spec.uci_elo
    else:
        if "UCI_LimitStrength" in engine.options:
            opts["UCI_LimitStrength"] = False
        if spec.skill_level is not None and "Skill Level" in engine.options:
            opts["Skill Level"] = spec.skill_level
    if opts:
        engine.configure(opts)


def play_batched_level(
    mcts: MCTS,
    engine: chess.engine.SimpleEngine,
    spec: LevelSpec,
    games: int,
    concurrent_games: int,
    max_plies: int,
    uci_time: float,
    rng: random.Random,
) -> Dict[str, Any]:
    """Play ``games`` alternating White/Black games using batched GPU MCTS."""
    wins = draws = losses = 0
    white_wdl = [0, 0, 0]
    black_wdl = [0, 0, 0]
    total_plies = 0

    limit = (
        chess.engine.Limit(nodes=spec.limit_nodes, depth=spec.limit_depth, time=uci_time)
        if (spec.limit_nodes is not None or spec.limit_depth is not None)
        else chess.engine.Limit(time=uci_time)
    )

    game_idx = 0
    active: List[Dict[str, Any]] = []

    def spawn_if_needed() -> None:
        nonlocal game_idx
        while len(active) < concurrent_games and game_idx < games:
            model_color = chess.WHITE if game_idx % 2 == 0 else chess.BLACK
            active.append(
                {
                    "id": game_idx,
                    "model_color": model_color,
                    "node": Node(ChessState.initial()),
                    "ply": 0,
                }
            )
            game_idx += 1

    spawn_if_needed()
    while active:
        model_slots = [slot for slot in active if slot["node"].state.current_player == slot["model_color"]]
        if model_slots:
            roots = [slot["node"] for slot in model_slots]
            mcts.search_roots(roots, add_root_noise=False)
            for slot, root in zip(model_slots, roots):
                legal, probs = root.visit_probs_compact(0.0)
                best_idx = max(range(len(probs)), key=probs.__getitem__)
                best_action = legal[best_idx]
                child = root.children.get(best_action)
                root.children.clear()
                slot["node"] = child if child is not None else Node(root.state.apply(best_action))
                slot["ply"] += 1

        # Advance opponent slots (and any slot that just became opponent's turn).
        opp_slots = [
            slot
            for slot in active
            if not slot["node"].state.terminal
            and slot["ply"] < max_plies
            and slot["node"].state.current_player != slot["model_color"]
        ]
        for slot in opp_slots:
            cur_node: Node = slot["node"]
            board = cur_node.state.board
            if spec.random_move_prob > 0.0 and rng.random() < spec.random_move_prob:
                mv = rng.choice(list(board.legal_moves))
            else:
                res = engine.play(board, limit)
                mv = res.move
                assert mv is not None
            opp_action = MoveEncoder.encode(mv, board.turn)
            child = cur_node.children.get(opp_action)
            cur_node.children.clear()
            slot["node"] = child if child is not None else Node(cur_node.state.apply(opp_action))
            slot["ply"] += 1

        still_active: List[Dict[str, Any]] = []
        for slot in active:
            st: ChessState = slot["node"].state
            if st.terminal or slot["ply"] >= max_plies:
                outcome = st.outcome_for(slot["model_color"]) if st.terminal else 0.0
                total_plies += slot["ply"]
                bucket = white_wdl if slot["model_color"] == chess.WHITE else black_wdl
                if outcome > 0:
                    wins += 1
                    bucket[0] += 1
                elif outcome < 0:
                    losses += 1
                    bucket[2] += 1
                else:
                    draws += 1
                    bucket[1] += 1
            else:
                still_active.append(slot)
        active = still_active
        spawn_if_needed()

    score = (wins + 0.5 * draws) / max(1, games)
    return {
        "target_elo": spec.target_elo,
        "mode": spec.mode,
        "uci_elo": spec.uci_elo,
        "skill_level": spec.skill_level,
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "white_wdl": white_wdl,
        "black_wdl": black_wdl,
        "score": score,
        "avg_plies": total_plies / max(1, games),
    }


def parse_elo_grid(start_elo: int, end_elo: int, step_elo: int) -> List[int]:
    if step_elo <= 0 or end_elo < start_elo:
        raise ValueError("invalid Elo range")
    return list(range(start_elo, end_elo + 1, step_elo))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test an AlphaZero Chess checkpoint against Stockfish 700..1500 Elo")
    parser.add_argument("--checkpoint", type=Path, default=None, help="defaults to H100 checkpoint if present")
    parser.add_argument("--uci-engine", type=str, default="stockfish", help="path or binary name of UCI engine")
    parser.add_argument("--start-elo", type=int, default=700)
    parser.add_argument("--end-elo", type=int, default=1500)
    parser.add_argument("--step-elo", type=int, default=100)
    parser.add_argument("--games-per-elo", type=int, default=16)
    parser.add_argument("--concurrent-games", type=int, default=16, help="concurrent games batched on GPU")
    parser.add_argument("--simulations", type=int, default=1024, help="MCTS simulations per move")
    parser.add_argument("--fpu-reduction", type=float, default=0.25)
    parser.add_argument("--max-plies", type=int, default=260)
    parser.add_argument("--uci-time", type=float, default=0.04, help="seconds per Stockfish move")
    parser.add_argument(
        "--subfloor-mode",
        choices=("calibrated", "skill-only", "clamp-uci"),
        default="calibrated",
        help="how to handle Elo targets below Stockfish's UCI_Elo minimum (1320)",
    )
    parser.add_argument("--threads", type=int, default=1, help="Stockfish UCI Threads option")
    parser.add_argument("--no-ema", action="store_true", help="evaluate raw model weights instead of ema_model")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--log-file", type=Path, default=Path("checkpoints/stockfish_gauntlet.log"))
    parser.add_argument("--json-out", type=Path, default=Path("checkpoints/stockfish_gauntlet.json"))
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ckpt = resolve_default_checkpoint(args.checkpoint)
    if not ckpt.exists():
        raise SystemExit(f"checkpoint not found: {ckpt}")

    elos = parse_elo_grid(args.start_elo, args.end_elo, args.step_elo)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp and args.bf16) else torch.float16
    use_cl = args.channels_last and device.type == "cuda"

    net, cfg = load_network(ckpt, device, use_ema=not args.no_ema)
    if use_cl:
        net = net.to(memory_format=torch.channels_last)

    mcts = MCTS(
        net,
        simulations=args.simulations,
        device=device,
        fpu_reduction=args.fpu_reduction,
        amp=amp,
        amp_dtype=amp_dtype,
        channels_last=use_cl,
    )

    try:
        engine = chess.engine.SimpleEngine.popen_uci(args.uci_engine)
    except FileNotFoundError as exc:
        raise SystemExit(
            f"UCI engine '{args.uci_engine}' not found. Install Stockfish (e.g. `sudo apt install -y stockfish`) "
            "or pass --uci-engine /path/to/stockfish."
        ) from exc

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    rng = random.Random(args.seed)

    with args.log_file.open("a", encoding="utf-8", buffering=1) as log_fh:
        def log(msg: str) -> None:
            print(msg, flush=True)
            log_fh.write(msg + "\n")
            log_fh.flush()

        try:
            if "Threads" in engine.options:
                engine.configure({"Threads": args.threads})
            uci_opt = engine.options.get("UCI_Elo")
            uci_elo_min = int(uci_opt.min) if (uci_opt and uci_opt.min is not None) else None
            uci_elo_max = int(uci_opt.max) if (uci_opt and uci_opt.max is not None) else None
            has_skill = "Skill Level" in engine.options

            log(
                f"=== Stockfish Gauntlet | ckpt={ckpt} iter={cfg.get('_iteration')} "
                f"games={cfg.get('_total_games')} sims={args.simulations} "
                f"batch={args.concurrent_games} device={device} engine={args.uci_engine} "
                f"uci_elo_range=({uci_elo_min},{uci_elo_max}) ==="
            )

            for elo in elos:
                t0 = time.perf_counter()
                spec = build_level_spec(
                    elo,
                    uci_elo_min=uci_elo_min,
                    uci_elo_max=uci_elo_max,
                    has_skill_level=has_skill,
                    subfloor_mode=args.subfloor_mode,
                )
                configure_uci_for_level(engine, spec)
                res = play_batched_level(
                    mcts=mcts,
                    engine=engine,
                    spec=spec,
                    games=args.games_per_elo,
                    concurrent_games=args.concurrent_games,
                    max_plies=args.max_plies,
                    uci_time=args.uci_time,
                    rng=rng,
                )
                res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                results.append(res)
                w_wdl = "/".join(map(str, res["white_wdl"]))
                b_wdl = "/".join(map(str, res["black_wdl"]))
                log(
                    f"elo={elo} mode={spec.mode} uci_elo={spec.uci_elo} skill={spec.skill_level} | "
                    f"MCTS W/D/L={res['wins']}/{res['draws']}/{res['losses']} "
                    f"(as_W={w_wdl}, as_B={b_wdl}) score={res['score']:.3f} "
                    f"avg_plies={res['avg_plies']:.1f} sec={res['elapsed_sec']}"
                )
        finally:
            engine.quit()

    payload = {
        "checkpoint": str(ckpt),
        "iteration": cfg.get("_iteration"),
        "total_games": cfg.get("_total_games"),
        "simulations": args.simulations,
        "games_per_elo": args.games_per_elo,
        "results": results,
    }
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

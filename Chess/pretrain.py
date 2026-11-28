"""Supervised pretraining on PGN games (e.g. Lichess 2000+ Elo) for ChessNetwork.

Supports ``.pgn``, ``.pgn.gz``, ``.pgn.zst``, and ``.zip`` inputs, multi-threaded
C++ PGN parsing/encoding (``--cpp-pgn``), BatchNorm / convolutional policy head /
3-class WDL value head, and tensor caching for rapid restarts.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
import io
from pathlib import Path
import random
import time
from typing import Iterator, List, Optional, Sequence, TextIO, Tuple
import zipfile

import chess
import chess.pgn
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

from .engine import INPUT_CHANNELS, ChessNetwork, ChessState, MoveEncoder, TrainForwardWrapper, prepare_network, unwrap_network


@contextmanager
def _open_pgn(path: Path) -> Iterator[TextIO]:
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            yield fh
        return
    if suffixes.endswith(".zst"):
        try:
            import zstandard as zstd
        except ImportError as exc:
            raise SystemExit("Install `zstandard` (`pip install zstandard`) to read .pgn.zst files") from exc
        with path.open("rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as stream:
                with io.TextIOWrapper(stream, encoding="utf-8", errors="replace") as txt:
                    yield txt
        return
    if suffixes.endswith(".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            pgn_names = [n for n in zf.namelist() if n.lower().endswith(".pgn")]
            if not pgn_names:
                raise SystemExit(f"No .pgn file found inside zip archive: {path}")
            with zf.open(pgn_names[0], "r") as bin_fh:
                with io.TextIOWrapper(bin_fh, encoding="utf-8", errors="replace") as txt:
                    yield txt
        return
    with path.open("rt", encoding="utf-8", errors="replace") as fh:
        yield fh


def _log_line(msg: str, log_fh: Optional[TextIO]) -> None:
    print(msg, flush=True)
    if log_fh is not None:
        log_fh.write(msg + "\n")
        log_fh.flush()


def _parse_elo(headers: chess.pgn.Headers, key: str) -> Optional[int]:
    raw = headers.get(key)
    if raw and raw.isdigit():
        return int(raw)
    return None


def _result_to_white_value(result: str) -> Optional[float]:
    if result == "1-0":
        return 1.0
    if result == "0-1":
        return -1.0
    if result == "1/2-1/2":
        return 0.0
    return None


def iter_pgn_samples(
    pgn_paths: Sequence[Path],
    min_elo: int,
    max_games: Optional[int],
    skip_opening_plies: int,
    sample_stride: int,
) -> Iterator[Tuple[torch.Tensor, int, float]]:
    parsed_games = 0
    for path in pgn_paths:
        with _open_pgn(path) as handle:
            while True:
                if max_games is not None and parsed_games >= max_games:
                    return
                game = chess.pgn.read_game(handle)
                if game is None:
                    break
                variant = game.headers.get("Variant", "Standard")
                if variant not in ("Standard", ""):
                    continue
                white_value = _result_to_white_value(game.headers.get("Result", "*"))
                if white_value is None:
                    continue
                w_elo = _parse_elo(game.headers, "WhiteElo")
                b_elo = _parse_elo(game.headers, "BlackElo")
                if min_elo > 0:
                    if w_elo is None or b_elo is None or min(w_elo, b_elo) < min_elo:
                        continue

                parsed_games += 1
                state = ChessState.initial()
                for ply, move in enumerate(game.mainline_moves()):
                    if state.terminal:
                        break
                    if ply >= skip_opening_plies and (ply - skip_opening_plies) % sample_stride == 0:
                        action = MoveEncoder.encode(move, state.current_player)
                        target_val = white_value if state.current_player == chess.WHITE else -white_value
                        yield state.encode().half(), action, target_val
                    state = state.apply_move(move)


def _iter_raw_pgn_chunks(
    pgn_paths: Sequence[Path], max_games: Optional[int], chunk_games: int = 8192
) -> Iterator[List[str]]:
    buf: List[str] = []
    yielded = 0
    for path in pgn_paths:
        with _open_pgn(path) as handle:
            cur_lines: List[str] = []
            seen_moves = False
            for line in handle:
                if line.startswith("[Event ") and seen_moves:
                    buf.append("".join(cur_lines))
                    cur_lines.clear()
                    seen_moves = False
                    yielded += 1
                    if len(buf) >= chunk_games:
                        yield buf
                        buf = []
                    if max_games is not None and yielded >= max_games:
                        if buf:
                            yield buf
                        return
                cur_lines.append(line)
                if line.strip() and not line.startswith("["):
                    seen_moves = True
            if cur_lines and seen_moves:
                buf.append("".join(cur_lines))
                yielded += 1
                if len(buf) >= chunk_games:
                    yield buf
                    buf = []
                if max_games is not None and yielded >= max_games:
                    if buf:
                        yield buf
                    return
    if buf:
        yield buf


def _load_samples_cpp(
    pgn_paths: Sequence[Path],
    min_elo: int,
    max_games: Optional[int],
    skip_opening_plies: int,
    sample_stride: int,
    max_samples: int,
    parse_workers: int,
    log_fh: Optional[TextIO],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from .cpp_backend import get_cpp_extension

    ext = get_cpp_extension()
    t0 = time.time()
    cap = min(max_samples, 4096)
    states_t = torch.empty((cap, INPUT_CHANNELS, 8, 8), dtype=torch.float16)
    actions_t = torch.empty((cap,), dtype=torch.long)
    values_t = torch.empty((cap,), dtype=torch.float32)
    collected = 0

    for chunk in _iter_raw_pgn_chunks(pgn_paths, max_games=max_games):
        remaining = max(0, max_samples - collected)
        if remaining == 0:
            break
        cs, ca, cv = ext.parse_pgn_batch(
            chunk, min_elo, skip_opening_plies, max(1, sample_stride), remaining, max(1, parse_workers)
        )
        n = int(ca.numel())
        if n > 0:
            if collected + n > cap:
                new_cap = min(max_samples, max(collected + n, cap * 2))
                new_s = torch.empty((new_cap, INPUT_CHANNELS, 8, 8), dtype=torch.float16)
                new_a = torch.empty((new_cap,), dtype=torch.long)
                new_v = torch.empty((new_cap,), dtype=torch.float32)
                if collected > 0:
                    new_s[:collected].copy_(states_t[:collected])
                    new_a[:collected].copy_(actions_t[:collected])
                    new_v[:collected].copy_(values_t[:collected])
                states_t, actions_t, values_t = new_s, new_a, new_v
                cap = new_cap
            states_t[collected : collected + n].copy_(cs)
            actions_t[collected : collected + n].copy_(ca)
            values_t[collected : collected + n].copy_(cv)
            collected += n
            _log_line(f"parsed {collected:,} positions (C++ {parse_workers}t) in {time.time() - t0:.1f}s...", log_fh)
        if collected >= max_samples:
            break
    if collected == 0:
        raise SystemExit("No matching positions found in PGN input (check --min-elo or PGN headers).")
    return states_t[:collected], actions_t[:collected], values_t[:collected]


def _value_loss_fn(pred_v: torch.Tensor, target_v: torch.Tensor, wdl: bool) -> torch.Tensor:
    if wdl:
        target_cls = torch.where(target_v > 0.5, 0, torch.where(target_v < -0.5, 2, 1))
        return F.cross_entropy(pred_v.float(), target_cls)
    return F.mse_loss(pred_v.float(), target_v)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Supervised pretraining from PGN files")
    parser.add_argument("--pgn", type=Path, nargs="+", required=True, help="one or more .pgn / .pgn.gz / .pgn.zst / .zip paths")
    parser.add_argument("--min-elo", type=int, default=2000, help="minimum Elo for both players (0 disables filter)")
    parser.add_argument("--max-games", type=int, default=None, help="cap number of parsed games")
    parser.add_argument("--max-samples", type=int, default=800_000, help="cap in-memory training samples per chunk")
    parser.add_argument("--skip-opening-plies", type=int, default=4)
    parser.add_argument("--sample-stride", type=int, default=1, help="keep 1 out of every N plies to reduce correlation")
    parser.add_argument("--cpp-pgn", action="store_true", help="use multi-threaded C++ PGN parser and encoder")
    parser.add_argument("--parse-workers", type=int, default=7, help="C++ PGN parser thread count")
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--se", action="store_true", help="enable Squeeze-and-Excitation channel attention")
    parser.add_argument("--bn", action="store_true", help="use BatchNorm2d instead of GroupNorm")
    parser.add_argument("--conv-policy", action="store_true", help="use convolutional 8x8x73 policy head")
    parser.add_argument("--wdl", action="store_true", help="use 3-class WDL cross-entropy value head")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-weight", type=float, default=0.5, help="weight on value loss")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/chess_pretrained.pt"))
    parser.add_argument("--cache-path", type=Path, default=None, help="optional .pt tensor cache path (e.g. in /var/tmp)")
    parser.add_argument("--log-file", type=Path, default=None, help="append unbuffered pretrain logs to file")
    parser.add_argument("--val-split", type=float, default=0.05, help="held-out validation fraction (0 disables)")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes")
    parser.add_argument("--device", default=None)
    parser.add_argument("--bf16", action="store_true", help="use bfloat16 autocast on CUDA")
    parser.add_argument("--channels-last", action="store_true", help="use channels_last memory format on CUDA")
    parser.add_argument("--compile", action="store_true", help="compile model with torch.compile(dynamic=True)")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    amp = device.type == "cuda" and not args.no_amp
    amp_dtype = torch.bfloat16 if (amp and args.bf16) else torch.float16
    use_channels_last = args.channels_last and device.type == "cuda"

    log_fh: Optional[TextIO] = None
    if args.log_file is not None:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        log_fh = args.log_file.open("a", encoding="utf-8", buffering=1)

    try:
        t0 = time.time()
        if args.cache_path is not None and args.cache_path.exists():
            cached = torch.load(args.cache_path, map_location="cpu", weights_only=False)
            states_t = cached["states"]
            actions_t = cached["actions"]
            values_t = cached["values"]
            _log_line(
                f"loaded cached {len(states_t):,} positions from {args.cache_path} in {time.time() - t0:.1f}s",
                log_fh,
            )
        else:
            if args.cpp_pgn:
                states_t, actions_t, values_t = _load_samples_cpp(
                    args.pgn,
                    args.min_elo,
                    args.max_games,
                    args.skip_opening_plies,
                    max(1, args.sample_stride),
                    args.max_samples,
                    args.parse_workers,
                    log_fh,
                )
            else:
                obs_list: List[torch.Tensor] = []
                act_list: List[int] = []
                val_list: List[float] = []
                for obs, action, val in iter_pgn_samples(
                    args.pgn, args.min_elo, args.max_games, args.skip_opening_plies, max(1, args.sample_stride)
                ):
                    obs_list.append(obs)
                    act_list.append(action)
                    val_list.append(val)
                    if len(obs_list) % 100_000 == 0:
                        _log_line(f"parsed {len(obs_list):,} positions in {time.time() - t0:.1f}s...", log_fh)
                    if len(obs_list) >= args.max_samples:
                        break
                if not obs_list:
                    raise SystemExit("No matching positions found in PGN input (check --min-elo or PGN headers).")
                states_t = torch.stack(obs_list)
                actions_t = torch.tensor(act_list, dtype=torch.long)
                values_t = torch.tensor(val_list, dtype=torch.float32)

            _log_line(f"loaded {len(states_t):,} positions in {time.time() - t0:.1f}s", log_fh)
            if args.cache_path is not None:
                args.cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_cache = args.cache_path.with_name(f"{args.cache_path.name}.tmp")
                torch.save({"states": states_t, "actions": actions_t, "values": values_t}, tmp_cache)
                tmp_cache.replace(args.cache_path)
                _log_line(f"saved parsed dataset cache to {args.cache_path}", log_fh)

        full_ds = TensorDataset(states_t, actions_t, values_t)
        total_n = len(states_t)
        val_n = int(total_n * args.val_split) if (0.0 < args.val_split < 0.5 and total_n >= 40) else 0
        if val_n > 0:
            perm = torch.randperm(total_n).tolist()
            train_ds: torch.utils.data.Dataset = Subset(full_ds, perm[val_n:])
            val_ds: Optional[torch.utils.data.Dataset] = Subset(full_ds, perm[:val_n])
        else:
            train_ds = full_ds
            val_ds = None

        loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=max(0, args.num_workers),
            persistent_workers=(args.num_workers > 0),
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        val_loader = (
            DataLoader(
                val_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=(device.type == "cuda"),
            )
            if val_ds is not None
            else None
        )

        raw_network = ChessNetwork(
            channels=args.channels,
            blocks=args.blocks,
            use_se=args.se,
            use_bn=args.bn,
            conv_policy=args.conv_policy,
            wdl_value=args.wdl,
        ).to(device)
        optimizer = torch.optim.AdamW(raw_network.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        train_module = TrainForwardWrapper(raw_network)
        network = prepare_network(train_module, device, channels_last=use_channels_last, compile_model=args.compile)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs * len(loader)))
        scaler = torch.amp.GradScaler("cuda", enabled=amp and amp_dtype == torch.float16)
        use_scaler = amp and amp_dtype == torch.float16

        params = sum(p.numel() for p in raw_network.parameters())
        _log_line(
            f"pretrain device={device} amp={amp}({amp_dtype}) channels_last={use_channels_last} compile={args.compile} "
            f"cpp_pgn={args.cpp_pgn} channels={args.channels} blocks={args.blocks} se={args.se} "
            f"bn={args.bn} conv_policy={args.conv_policy} wdl={args.wdl} params={params:,}",
            log_fh,
        )

        for epoch in range(1, args.epochs + 1):
            network.train()
            ep_start = time.time()
            p_sum = v_sum = acc_sum = 0.0
            n_batches = 0
            for batch_s, batch_a, batch_v in loader:
                batch_s = batch_s.to(device, non_blocking=True)
                batch_s = batch_s.to(amp_dtype) if amp else batch_s.float()
                if use_channels_last:
                    batch_s = batch_s.to(memory_format=torch.channels_last)
                batch_a = batch_a.to(device, non_blocking=True)
                batch_v = batch_v.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=amp):
                    logits, pred_v = network(batch_s)
                    p_loss = F.cross_entropy(logits.float(), batch_a)
                    v_loss = _value_loss_fn(pred_v, batch_v, args.wdl)
                    loss = p_loss + args.value_weight * v_loss

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(raw_network.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(raw_network.parameters(), 5.0)
                    optimizer.step()
                scheduler.step()

                with torch.no_grad():
                    acc = (logits.argmax(dim=1) == batch_a).float().mean().item()
                p_sum += float(p_loss.item())
                v_sum += float(v_loss.item())
                acc_sum += acc
                n_batches += 1

            val_str = ""
            if val_loader is not None:
                network.eval()
                vp_sum = vv_sum = vacc_sum = 0.0
                vn = 0
                with torch.inference_mode():
                    for batch_s, batch_a, batch_v in val_loader:
                        batch_s = batch_s.to(device, non_blocking=True)
                        batch_s = batch_s.to(amp_dtype) if amp else batch_s.float()
                        if use_channels_last:
                            batch_s = batch_s.to(memory_format=torch.channels_last)
                        batch_a = batch_a.to(device, non_blocking=True)
                        batch_v = batch_v.to(device, non_blocking=True)
                        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp):
                            logits, pred_v = network(batch_s)
                            vp = F.cross_entropy(logits.float(), batch_a)
                            vv = _value_loss_fn(pred_v, batch_v, args.wdl)
                        vp_sum += float(vp.item())
                        vv_sum += float(vv.item())
                        vacc_sum += float((logits.argmax(dim=1) == batch_a).float().mean().item())
                        vn += 1
                val_str = (
                    f" val_policy={vp_sum / vn:.4f} val_value={vv_sum / vn:.4f} "
                    f"val_top1={vacc_sum / vn:.3f}"
                )

            _log_line(
                f"epoch={epoch}/{args.epochs} policy_loss={p_sum / n_batches:.4f} "
                f"value_loss={v_sum / n_batches:.4f} top1_acc={acc_sum / n_batches:.3f}"
                f"{val_str} seconds={time.time() - ep_start:.1f}",
                log_fh,
            )

        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.checkpoint.with_name(f"{args.checkpoint.name}.tmp")
        config = {
            "channels": args.channels,
            "blocks": args.blocks,
            "se": args.se,
            "bn": args.bn,
            "conv_policy": args.conv_policy,
            "wdl": args.wdl,
            "pretrained_samples": len(states_t),
        }
        torch.save(
            {
                "iteration": 0,
                "total_games": 0,
                "model": unwrap_network(network).state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": config,
            },
            tmp,
        )
        tmp.replace(args.checkpoint)
        _log_line(f"saved pretrained checkpoint to {args.checkpoint}", log_fh)
    finally:
        if log_fh is not None:
            log_fh.close()


if __name__ == "__main__":
    main()

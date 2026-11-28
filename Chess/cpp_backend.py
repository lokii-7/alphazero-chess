"""JIT-compiled C++ bitboard chess, multi-threaded MCTS, and PGN parser backend."""

from __future__ import annotations

import atexit
import io
import os
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import chess
import torch
from torch import nn
from torch.utils.cpp_extension import load

from .engine import ChessNetwork, CompactSample, INPUT_CHANNELS, unwrap_network

_EXT = None


def get_cpp_extension():
    """Compile (once, cached) and return the ``az_chess_cpp`` C++ extension."""
    global _EXT
    if _EXT is not None:
        return _EXT
    src = Path(__file__).with_name("cpp_engine.cpp")
    build_dir = os.environ.get("AZ_CPP_BUILD_DIR")
    if build_dir:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    pydeps_bin = Path(__file__).resolve().parent.parent / ".pydeps" / "bin"
    if pydeps_bin.is_dir():
        cur_path = os.environ.get("PATH", "")
        if str(pydeps_bin) not in cur_path.split(os.pathsep):
            os.environ["PATH"] = f"{pydeps_bin}{os.pathsep}{cur_path}" if cur_path else str(pydeps_bin)
    _EXT = load(
        name="az_chess_cpp",
        sources=[str(src)],
        extra_cflags=["-O3", "-march=native"],
        build_directory=build_dir,
        verbose=False,
    )
    atexit.register(_EXT.release_resources)
    return _EXT


def _sync_cpp_jit_model(
    network: ChessNetwork,
    device: torch.device,
    amp: bool,
    amp_dtype: torch.dtype,
    channels_last: bool,
) -> None:
    """Trace ``network`` once and load directly into the C++ LibTorch runner (zero GIL during self-play)."""
    ext = get_cpp_extension()
    use_amp = amp and device.type == "cuda"
    target_dtype = amp_dtype if use_amp else torch.float32
    use_cl = channels_last and device.type == "cuda"

    eval_copy = ChessNetwork(
        channels=network.channels,
        blocks=network.blocks,
        use_se=network.use_se,
        use_bn=network.use_bn,
        conv_policy=network.conv_policy,
        wdl_value=network.wdl_value,
    ).to(device=device, dtype=target_dtype)
    if use_cl:
        eval_copy = eval_copy.to(memory_format=torch.channels_last)
    eval_copy.load_state_dict(network.state_dict())
    eval_copy.eval()

    example = torch.zeros((2, INPUT_CHANNELS, 8, 8), device=device, dtype=target_dtype)
    if use_cl:
        example = example.to(memory_format=torch.channels_last)
    with torch.inference_mode():
        traced = torch.jit.trace(eval_copy, example, check_trace=False)
    buf = io.BytesIO()
    torch.jit.save(traced, buf)
    dtype_str = "bfloat16" if target_dtype == torch.bfloat16 else ("float16" if target_dtype == torch.float16 else "float32")
    ext.load_jit_model(buf.getvalue(), str(device), dtype_str, use_cl)


def cpp_self_play_pool(
    network: nn.Module,
    num_games: int,
    concurrent_games: int,
    num_workers: int,
    simulations: int,
    device: torch.device,
    temperature_moves: int = 24,
    temperature: float = 1.0,
    max_plies: int = 300,
    amp: bool = True,
    amp_dtype: torch.dtype = torch.float16,
    channels_last: bool = False,
    tree_reuse: bool = True,
    playout_cap_prob: float = 0.25,
    fast_simulations: Optional[int] = None,
    resign_threshold: Optional[float] = None,
    resign_plies: int = 3,
    resign_disable_prob: float = 0.1,
    fpu_reduction: float = 0.25,
    forced_playouts_k: float = 2.0,
    policy_pruning: bool = True,
    random_opening_plies: int = 0,
    random_opening_prob: float = 0.0,
    target_eval_batch: int = 512,
    batch_coalesce_ms: float = 1.0,
    use_cpp_jit: bool = False,
    seed: int = 7,
    on_game_finished: Optional[Callable[[int, Sequence[Tuple], Optional[chess.Color], str], None]] = None,
) -> List[List[CompactSample]]:
    """Run C++ double-buffered multi-threaded MCTS self-play with zero-alloc pinned staging or pure LibTorch JIT."""
    if num_games < 1:
        return []
    ext = get_cpp_extension()
    fast_sims = max(8, simulations // 3) if fast_simulations is None else max(1, fast_simulations)
    use_amp = amp and device.type == "cuda"
    use_cl = channels_last and device.type == "cuda"
    network.eval()

    if use_cpp_jit:
        _sync_cpp_jit_model(unwrap_network(network), device, amp=use_amp, amp_dtype=amp_dtype, channels_last=use_cl)
        eval_fn = None
    else:
        def eval_fn(
            obs_pinned: torch.Tensor, legal_pinned: torch.Tensor, lens_pinned: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            if device.type == "cuda":
                obs_dev = obs_pinned.to(device, non_blocking=True)
                if not use_amp:
                    obs_dev = obs_dev.float()
                if use_cl:
                    obs_dev = obs_dev.to(memory_format=torch.channels_last)
                legal_dev = legal_pinned.to(device, non_blocking=True)
                lens_dev = lens_pinned.to(device, non_blocking=True)
            else:
                obs_dev = obs_pinned.to(device).float()
                legal_dev = legal_pinned.to(device)
                lens_dev = lens_pinned.to(device)

            max_l = int(legal_dev.shape[1])
            with torch.inference_mode():
                autocast = (
                    torch.autocast("cuda", dtype=amp_dtype)
                    if use_amp
                    else torch.autocast("cpu", enabled=False)
                )
                with autocast:
                    logits, values = network(obs_dev)

                gathered = torch.gather(logits.float(), 1, legal_dev)
                col_idx = torch.arange(max_l, device=gathered.device).unsqueeze(0)
                valid_mask = col_idx < lens_dev.unsqueeze(1)
                gathered = gathered.masked_fill(~valid_mask, float("-inf"))
                priors = torch.softmax(gathered, dim=1)
                priors = torch.nan_to_num(torch.where(valid_mask, priors, 0.0), nan=0.0)

            return priors.cpu(), values.float().cpu()

    raw_games = ext.run_self_play(
        eval_fn,
        bool(use_cpp_jit),
        bool(device.type == "cuda"),
        int(num_games),
        int(concurrent_games),
        int(max(1, num_workers)),
        int(simulations),
        int(fast_sims),
        float(playout_cap_prob),
        1.5,
        float(fpu_reduction),
        float(forced_playouts_k),
        bool(policy_pruning),
        int(temperature_moves),
        float(temperature),
        int(max_plies),
        bool(tree_reuse),
        resign_threshold,
        int(resign_plies),
        float(resign_disable_prob),
        int(random_opening_plies),
        float(random_opening_prob),
        int(target_eval_batch),
        float(batch_coalesce_ms),
        int(seed),
    )

    completed: List[List[CompactSample]] = []
    for idx, (samples, winner, reason) in enumerate(raw_games):
        compact_only: List[CompactSample] = [(s[0], s[1], s[2], float(s[3])) for s in samples]
        completed.append(compact_only)
        if on_game_finished is not None:
            on_game_finished(idx, samples, winner, reason)
    return completed

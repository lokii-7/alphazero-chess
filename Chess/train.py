"""Self-play training entry point for full-game chess.

Supports single-process pooled self-play, persistent Python multiprocess CPU
workers (``--workers``), or the double-buffered C++ bitboard/MCTS engine
(``--cpp-mcts``) with pure-C++ LibTorch inference (``--cpp-jit``) or bucketed
CUDA Graphs (``--cuda-graphs``), zero-GC flat replay buffer with CUDA copy-stream
prefetching, BatchNorm / convolutional 8x8x73 policy head / 3-class WDL value head,
KataGo forced playouts, policy target pruning, surprise weighting, EMA, live
logging, and periodic Elo evaluation.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, TextIO, Tuple, Union

import chess
import torch
import torch.nn.functional as F

from .engine import (
    INPUT_CHANNELS,
    BucketedCUDAGraphNetwork,
    ChessNetwork,
    CompactSample,
    EMAWeights,
    MCTS,
    TrainForwardWrapper,
    prepare_network,
    self_play_pool,
    unwrap_network,
)
from .evaluate import greedy_material_move, play_match
from .parallel import MAX_LEGAL_ACTIONS, PersistentSelfPlayServer


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def _log_line(msg: str, log_fh: Optional[TextIO]) -> None:
    print(msg, flush=True)
    if log_fh is not None:
        log_fh.write(msg + "\n")
        log_fh.flush()


class FlatReplayBuffer:
    """Zero-GC contiguous tensor ring buffer for self-play training samples."""

    def __init__(self, max_capacity: int, initial_alloc: int = 4096) -> None:
        self.max_capacity = max(1, int(max_capacity))
        self.alloc_cap = min(self.max_capacity, max(64, int(initial_alloc)))
        self.size = 0
        self.cursor = 0
        self._alloc(self.alloc_cap)

    def _alloc(self, cap: int) -> None:
        self.obs = torch.empty((cap, INPUT_CHANNELS, 8, 8), dtype=torch.float16)
        self.legal_idx = torch.zeros((cap, MAX_LEGAL_ACTIONS), dtype=torch.int16)
        self.legal_prob = torch.zeros((cap, MAX_LEGAL_ACTIONS), dtype=torch.float16)
        self.legal_len = torch.zeros((cap,), dtype=torch.int16)
        self.values = torch.zeros((cap,), dtype=torch.float32)
        self.weights = torch.ones((cap,), dtype=torch.float32)

    def _grow_if_needed(self, incoming: int) -> None:
        needed = self.size + incoming
        if needed <= self.alloc_cap or self.alloc_cap >= self.max_capacity:
            return
        new_cap = min(self.max_capacity, max(needed, self.alloc_cap * 2))
        new_obs = torch.empty((new_cap, INPUT_CHANNELS, 8, 8), dtype=torch.float16)
        new_lidx = torch.zeros((new_cap, MAX_LEGAL_ACTIONS), dtype=torch.int16)
        new_lprob = torch.zeros((new_cap, MAX_LEGAL_ACTIONS), dtype=torch.float16)
        new_llen = torch.zeros((new_cap,), dtype=torch.int16)
        new_val = torch.zeros((new_cap,), dtype=torch.float32)
        new_w = torch.ones((new_cap,), dtype=torch.float32)
        if self.size > 0:
            new_obs[: self.size].copy_(self.obs[: self.size])
            new_lidx[: self.size].copy_(self.legal_idx[: self.size])
            new_lprob[: self.size].copy_(self.legal_prob[: self.size])
            new_llen[: self.size].copy_(self.legal_len[: self.size])
            new_val[: self.size].copy_(self.values[: self.size])
            new_w[: self.size].copy_(self.weights[: self.size])
        self.obs = new_obs
        self.legal_idx = new_lidx
        self.legal_prob = new_lprob
        self.legal_len = new_llen
        self.values = new_val
        self.weights = new_w
        self.alloc_cap = new_cap

    def __len__(self) -> int:
        return self.size

    def extend_samples(self, samples: Sequence[Tuple], surprise_weight: float = 0.0) -> None:
        n = len(samples)
        if n == 0:
            return
        self._grow_if_needed(n)
        for sample in samples:
            obs_t, l_idx, l_prob, outcome = sample[0], sample[1], sample[2], float(sample[3])
            root_val = float(sample[4]) if len(sample) > 4 else outcome
            pos = self.cursor
            self.obs[pos].copy_(obs_t)
            l_len = min(MAX_LEGAL_ACTIONS, int(l_idx.numel()))
            self.legal_len[pos] = l_len
            if l_len > 0:
                self.legal_idx[pos, :l_len].copy_(l_idx[:l_len])
                self.legal_prob[pos, :l_len].copy_(l_prob[:l_len])
            self.values[pos] = outcome
            if surprise_weight > 0.0:
                err = min(2.0, abs(outcome - root_val))
                self.weights[pos] = 0.5 + surprise_weight * err
            else:
                self.weights[pos] = 1.0
            self.cursor = (pos + 1) % self.max_capacity
            if self.size < self.max_capacity:
                self.size += 1

    def sample_batch(
        self, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,))
        lens = self.legal_len[idx]
        max_l = max(1, int(lens.max().item()))
        return (
            self.obs[idx],
            self.legal_idx[idx, :max_l],
            self.legal_prob[idx, :max_l],
            lens,
            self.values[idx],
            self.weights[idx],
        )

    def state_dict(self) -> Dict[str, object]:
        return {
            "format": "flat_v1",
            "size": self.size,
            "cursor": self.cursor,
            "obs": self.obs[: self.size],
            "legal_idx": self.legal_idx[: self.size],
            "legal_prob": self.legal_prob[: self.size],
            "legal_len": self.legal_len[: self.size],
            "values": self.values[: self.size],
            "weights": self.weights[: self.size],
        }

    def load_state_dict(self, state: object) -> None:
        if isinstance(state, list):
            self.extend_samples(state[-self.max_capacity :], surprise_weight=0.0)
            return
        if not isinstance(state, dict) or state.get("format") != "flat_v1":
            raise ValueError("unrecognized replay buffer checkpoint format")
        n = min(self.max_capacity, int(state["size"]))
        if n <= 0:
            return
        self._grow_if_needed(n)
        self.obs[:n].copy_(state["obs"][-n:])
        self.legal_idx[:n].copy_(state["legal_idx"][-n:])
        self.legal_prob[:n].copy_(state["legal_prob"][-n:])
        self.legal_len[:n].copy_(state["legal_len"][-n:])
        self.values[:n].copy_(state["values"][-n:])
        self.weights[:n].copy_(state["weights"][-n:])
        self.size = n
        self.cursor = n % self.max_capacity


def _build_batch_tensors(
    batch: Sequence[CompactSample],
    device: torch.device,
    amp: bool,
    amp_dtype: torch.dtype,
    channels_last: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Legacy list-batch builder kept for compatibility with external callers/tests."""
    states = torch.stack([s[0] for s in batch])
    states = states.to(amp_dtype) if amp else states.float()

    lengths = [int(s[1].numel()) for s in batch]
    non_empty_idx = [s[1] for s in batch if s[1].numel() > 0]
    if non_empty_idx:
        rows = torch.repeat_interleave(
            torch.arange(len(batch), dtype=torch.long),
            torch.tensor(lengths, dtype=torch.long),
        )
        cols = torch.cat(non_empty_idx).long()
        probs = torch.cat([s[2] for s in batch if s[2].numel() > 0]).float()
    else:
        rows = torch.empty(0, dtype=torch.long)
        cols = torch.empty(0, dtype=torch.long)
        probs = torch.empty(0, dtype=torch.float32)
    target_values = torch.tensor([s[3] for s in batch], dtype=torch.float32)

    if device.type == "cuda":
        states = states.pin_memory().to(device, non_blocking=True)
        if channels_last:
            states = states.to(memory_format=torch.channels_last)
        rows = rows.pin_memory().to(device, non_blocking=True)
        cols = cols.pin_memory().to(device, non_blocking=True)
        probs = probs.pin_memory().to(device, non_blocking=True)
        target_values = target_values.pin_memory().to(device, non_blocking=True)
    else:
        states = states.to(device)
        rows = rows.to(device)
        cols = cols.to(device)
        probs = probs.to(device)
        target_values = target_values.to(device)
    return states, rows, cols, probs, target_values


def _transfer_flat_batch(
    batch_cpu: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    amp: bool,
    amp_dtype: torch.dtype,
    channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    obs_c, lidx_c, lprob_c, llen_c, val_c, w_c = batch_cpu
    if device.type == "cuda":
        obs_d = obs_c.to(device, non_blocking=True)
        obs_d = obs_d.to(amp_dtype) if amp else obs_d.float()
        if channels_last:
            obs_d = obs_d.to(memory_format=torch.channels_last)
        lidx_d = lidx_c.to(device, non_blocking=True).long()
        lprob_d = lprob_c.to(device, non_blocking=True).float()
        llen_d = llen_c.to(device, non_blocking=True).long()
        val_d = val_c.to(device, non_blocking=True)
        w_d = w_c.to(device, non_blocking=True)
        return obs_d, lidx_d, lprob_d, llen_d, val_d, w_d
    obs_d = obs_c.to(device)
    obs_d = obs_d.to(amp_dtype) if amp else obs_d.float()
    return (
        obs_d,
        lidx_c.to(device).long(),
        lprob_c.to(device).float(),
        llen_c.to(device).long(),
        val_c.to(device),
        w_c.to(device),
    )


def _compute_value_and_policy_loss(
    logits: torch.Tensor,
    v_out: torch.Tensor,
    lidx_d: torch.Tensor,
    lprob_d: torch.Tensor,
    valid_mask: torch.Tensor,
    val_d: torch.Tensor,
    norm_w: torch.Tensor,
    wdl: bool,
    sup_act_d: Optional[torch.Tensor] = None,
    sup_val_d: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rl_bs = int(lidx_d.shape[0])
    logits_rl = logits[:rl_bs]
    v_rl = v_out[:rl_bs]

    log_probs = F.log_softmax(logits_rl.float(), dim=1)
    gathered_lp = torch.gather(log_probs, 1, lidx_d.clamp_min(0))
    per_p_loss = -(torch.where(valid_mask, lprob_d, 0.0) * gathered_lp).sum(dim=1)
    rl_p_loss = (per_p_loss * norm_w).mean()

    if wdl:
        target_cls = torch.where(val_d > 0.5, 0, torch.where(val_d < -0.5, 2, 1))
        per_v_loss = F.cross_entropy(v_rl.float(), target_cls, reduction="none")
    else:
        per_v_loss = F.mse_loss(v_rl.float(), val_d, reduction="none")
    rl_v_loss = (per_v_loss * norm_w).mean()

    if sup_act_d is None or sup_val_d is None or sup_act_d.numel() == 0:
        return rl_p_loss, rl_v_loss

    sup_bs = int(sup_act_d.shape[0])
    total_bs = rl_bs + sup_bs
    logits_sup = logits[rl_bs:]
    v_sup = v_out[rl_bs:]
    sup_p_loss = F.cross_entropy(logits_sup.float(), sup_act_d)
    if wdl:
        sup_cls = torch.where(sup_val_d > 0.5, 0, torch.where(sup_val_d < -0.5, 2, 1))
        sup_v_loss = F.cross_entropy(v_sup.float(), sup_cls)
    else:
        sup_v_loss = F.mse_loss(v_sup.float(), sup_val_d)

    policy_loss = (rl_bs * rl_p_loss + sup_bs * sup_p_loss) / total_bs
    value_loss = (rl_bs * rl_v_loss + sup_bs * sup_v_loss) / total_bs
    return policy_loss, value_loss


class PretrainMixBuffer:
    """In-memory subset of cached supervised PGN samples mixed into RL batches to prevent forgetting."""

    def __init__(self, cache_path: Path, max_samples: int = 250_000, seed: int = 7) -> None:
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        states = payload["states"]
        actions = payload["actions"]
        values = payload["values"]
        del payload

        n = int(len(states))
        if max_samples > 0 and n > max_samples:
            gen = torch.Generator().manual_seed(seed)
            idx = torch.randperm(n, generator=gen)[:max_samples]
            self.obs = states[idx].clone()
            self.actions = actions[idx].clone()
            self.values = values[idx].clone()
        else:
            self.obs = states
            self.actions = actions
            self.values = values

    def __len__(self) -> int:
        return int(self.obs.shape[0])

    def sample_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, len(self), (batch_size,))
        return self.obs[idx], self.actions[idx], self.values[idx]


def _transfer_sup_batch(
    sup_cpu: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    amp: bool,
    amp_dtype: torch.dtype,
    channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    obs_c, act_c, val_c = sup_cpu
    if device.type == "cuda":
        obs_d = obs_c.to(device, non_blocking=True)
        obs_d = obs_d.to(amp_dtype) if amp else obs_d.float()
        if channels_last:
            obs_d = obs_d.to(memory_format=torch.channels_last)
        return (
            obs_d,
            act_c.to(device, non_blocking=True).long(),
            val_c.to(device, non_blocking=True).float(),
        )
    obs_d = obs_c.to(device)
    obs_d = obs_d.to(amp_dtype) if amp else obs_d.float()
    return obs_d, act_c.to(device).long(), val_c.to(device).float()


def train_on_replay(
    network: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    replay: Union[FlatReplayBuffer, Sequence[CompactSample]],
    device: torch.device,
    batch_size: int,
    steps: int,
    amp: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler,
    channels_last: bool = False,
    pretrain_mix_buf: Optional[PretrainMixBuffer] = None,
    pretrain_mix: float = 0.0,
) -> Tuple[float, float, float]:
    network.train()
    raw_net = unwrap_network(network)
    wdl = raw_net.wdl_value
    actual_batch = min(batch_size, len(replay))
    use_scaler = amp and amp_dtype == torch.float16
    total_sum = policy_sum = value_sum = 0.0

    if isinstance(replay, FlatReplayBuffer):
        copy_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        use_sup = (
            pretrain_mix_buf is not None
            and len(pretrain_mix_buf) > 0
            and 0.0 < pretrain_mix < 1.0
            and actual_batch >= 2
        )
        sup_bs = max(1, min(actual_batch - 1, int(round(actual_batch * pretrain_mix)))) if use_sup else 0
        rl_bs = actual_batch - sup_bs

        def _fetch_gpu():
            rl_cpu = replay.sample_batch(rl_bs)
            sup_cpu = pretrain_mix_buf.sample_batch(sup_bs) if sup_bs > 0 and pretrain_mix_buf is not None else None
            if copy_stream is not None:
                with torch.cuda.stream(copy_stream):
                    rl_d = _transfer_flat_batch(rl_cpu, device, amp, amp_dtype, channels_last)
                    sup_d = (
                        _transfer_sup_batch(sup_cpu, device, amp, amp_dtype, channels_last)
                        if sup_cpu is not None
                        else None
                    )
                    return rl_d, sup_d
            rl_d = _transfer_flat_batch(rl_cpu, device, amp, amp_dtype, channels_last)
            sup_d = (
                _transfer_sup_batch(sup_cpu, device, amp, amp_dtype, channels_last)
                if sup_cpu is not None
                else None
            )
            return rl_d, sup_d

        cur_rl, cur_sup = _fetch_gpu()
        for step_idx in range(steps):
            if copy_stream is not None:
                torch.cuda.current_stream(device=device).wait_stream(copy_stream)
            obs_d, lidx_d, lprob_d, llen_d, val_d, w_d = cur_rl
            sup_now = cur_sup
            if step_idx + 1 < steps:
                cur_rl, cur_sup = _fetch_gpu()

            max_l = int(lidx_d.shape[1])
            col_idx = torch.arange(max_l, device=device).unsqueeze(0)
            valid_mask = col_idx < llen_d.unsqueeze(1)
            norm_w = w_d / w_d.mean().clamp_min(1e-4)

            if sup_now is not None:
                sup_obs_d, sup_act_d, sup_val_d = sup_now
                obs_in = torch.cat([obs_d, sup_obs_d], dim=0)
                if channels_last and device.type == "cuda":
                    obs_in = obs_in.to(memory_format=torch.channels_last)
            else:
                obs_in = obs_d
                sup_act_d = None
                sup_val_d = None

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp):
                logits, v_out = network(obs_in)
                policy_loss, value_loss = _compute_value_and_policy_loss(
                    logits=logits,
                    v_out=v_out,
                    lidx_d=lidx_d,
                    lprob_d=lprob_d,
                    valid_mask=valid_mask,
                    val_d=val_d,
                    norm_w=norm_w,
                    wdl=wdl,
                    sup_act_d=sup_act_d,
                    sup_val_d=sup_val_d,
                )
                loss = policy_loss + value_loss

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_net.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(raw_net.parameters(), 5.0)
                optimizer.step()

            total_sum += float(loss.detach().item())
            policy_sum += float(policy_loss.detach().item())
            value_sum += float(value_loss.detach().item())
        return total_sum / steps, policy_sum / steps, value_sum / steps

    # Legacy sequence fallback
    for _ in range(steps):
        batch = random.sample(replay, actual_batch)
        states, rows, cols, probs, target_values = _build_batch_tensors(
            batch, device, amp, amp_dtype, channels_last=channels_last
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp):
            logits, v_out = network(states)
            log_probs = F.log_softmax(logits.float(), dim=1)
            policy_loss = (
                -(probs * log_probs[rows, cols]).sum() / actual_batch
                if rows.numel() > 0
                else logits.float().sum() * 0.0
            )
            if wdl:
                target_cls = torch.where(target_values > 0.5, 0, torch.where(target_values < -0.5, 2, 1))
                value_loss = F.cross_entropy(v_out.float(), target_cls)
            else:
                value_loss = F.mse_loss(v_out.float(), target_values)
            loss = policy_loss + value_loss
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_net.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_net.parameters(), 5.0)
            optimizer.step()
        total_sum += float(loss.detach().item())
        policy_sum += float(policy_loss.detach().item())
        value_sum += float(value_loss.detach().item())
    return total_sum / steps, policy_sum / steps, value_sum / steps


def _atomic_torch_save(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def save_checkpoint(
    path: Path,
    network: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    args: argparse.Namespace,
    total_games: int,
    ema: Optional[EMAWeights] = None,
) -> None:
    raw_net = unwrap_network(network)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    payload = {
        "iteration": iteration,
        "total_games": total_games,
        "model": raw_net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config,
    }
    if ema is not None:
        payload["ema_model"] = ema.net.state_dict()
        payload["ema_updates"] = ema.updates
    _atomic_torch_save(payload, path)


def default_replay_path(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_suffix(".replay.pt")


def save_replay(path: Path, replay: FlatReplayBuffer) -> None:
    _atomic_torch_save(replay.state_dict(), path)


def _compute_iteration_lr(
    lr_max: float,
    lr_min: Optional[float],
    iteration: int,
    end_iteration: int,
    warmup_iters: int = 0,
) -> float:
    if warmup_iters > 0 and iteration <= warmup_iters:
        base = lr_min if lr_min is not None else 0.1 * lr_max
        frac = max(0.0, min(1.0, iteration / warmup_iters))
        return base + (lr_max - base) * frac
    if lr_min is None or end_iteration <= 1:
        return lr_max
    start_decay = max(1, warmup_iters) if warmup_iters > 0 else 1
    progress = min(1.0, max(0.0, (iteration - start_decay) / max(1, end_iteration - start_decay)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def _run_periodic_eval(
    eval_net: ChessNetwork,
    device: torch.device,
    amp: bool,
    amp_dtype: torch.dtype,
    channels_last: bool,
    fpu_reduction: float,
    args: argparse.Namespace,
    iteration: int,
    log_fh: Optional[TextIO],
) -> None:
    search = MCTS(
        eval_net,
        simulations=args.eval_simulations,
        device=device,
        fpu_reduction=fpu_reduction,
        amp=amp,
        amp_dtype=amp_dtype,
        channels_last=channels_last,
    )
    rng = random.Random(args.seed + iteration * 97)
    w, d, l = play_match(search, lambda st: greedy_material_move(st.board, rng), args.eval_games, 200)
    score = (w + 0.5 * d) / max(1, args.eval_games)
    summary = f"eval iter={iteration} vs_greedy={w}/{d}/{l} score={score:.3f}"

    if args.eval_uci_engine:
        uci_proc = chess.engine.SimpleEngine.popen_uci(args.eval_uci_engine)
        try:
            try:
                uci_proc.configure({"UCI_LimitStrength": True, "UCI_Elo": args.eval_uci_elo})
            except chess.engine.EngineError:
                pass
            uw, ud, ul = play_match(
                search,
                lambda st: uci_proc.play(st.board, chess.engine.Limit(time=0.05)).move,  # type: ignore[arg-type]
                args.eval_games,
                200,
            )
            uscore = (uw + 0.5 * ud) / max(1, args.eval_games)
            summary += f" vs_uci({args.eval_uci_elo})={uw}/{ud}/{ul} score={uscore:.3f}"
        finally:
            uci_proc.quit()

    _log_line(summary, log_fh)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a full-game AlphaZero-style chess agent")
    parser.add_argument("--channels", type=int, default=96, help="network width; 96-256 fits RTX 4050/H100")
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--se", action="store_true", help="enable Squeeze-and-Excitation channel attention")
    parser.add_argument("--bn", action="store_true", help="use BatchNorm2d instead of GroupNorm")
    parser.add_argument("--conv-policy", action="store_true", help="use convolutional 8x8x73 policy head")
    parser.add_argument("--wdl", action="store_true", help="use 3-class WDL cross-entropy value head")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--games-per-iteration", type=int, default=32)
    parser.add_argument("--self-play-batch", type=int, default=32, help="concurrent games across workers")
    parser.add_argument("--workers", type=int, default=0, help="CPU self-play workers/threads (0 = single process)")
    parser.add_argument("--cpp-mcts", action="store_true", help="use double-buffered C++ bitboard + MCTS self-play engine")
    parser.add_argument("--cpp-jit", action="store_true", help="trace model to C++ LibTorch runner (zero GIL during self-play)")
    parser.add_argument("--target-eval-batch", type=int, default=512, help="max combined GPU eval batch size")
    parser.add_argument("--batch-coalesce-ms", type=float, default=1.0, help="coalescing window (ms) for GPU eval")
    parser.add_argument("--simulations", type=int, default=96)
    parser.add_argument("--fpu-reduction", type=float, default=0.25, help="First Play Urgency reduction for unvisited moves")
    parser.add_argument("--forced-playouts", type=float, default=0.0, help="KataGo forced playouts constant k (C++ MCTS)")
    parser.add_argument("--policy-pruning", action="store_true", help="prune forced exploration noise from recorded policy targets")
    parser.add_argument("--playout-cap-prob", type=float, default=1.0, help="probability of full search & recording policy (e.g. 0.25)")
    parser.add_argument("--fast-simulations", type=int, default=None, help="simulations on non-recorded plies when playout-cap-prob < 1")
    parser.add_argument("--resign-threshold", type=float, default=None, help="value threshold to resign (e.g. -0.92)")
    parser.add_argument("--resign-plies", type=int, default=3, help="consecutive low-value turns before resigning")
    parser.add_argument("--resign-disable-prob", type=float, default=0.1, help="fraction of games with resignation disabled")
    parser.add_argument("--random-opening-plies", type=int, default=0, help="max random opening plies for diversity (C++ MCTS)")
    parser.add_argument("--random-opening-prob", type=float, default=0.0, help="fraction of games starting with random opening plies")
    parser.add_argument("--temperature-moves", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--replay-size", type=int, default=80_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--training-steps", type=int, default=256)
    parser.add_argument("--max-epochs-per-iter", type=float, default=4.0, help="cap gradient updates when replay is small")
    parser.add_argument("--surprise-weight", type=float, default=0.0, help="KataGo value-surprise sample weighting factor")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--lr-min", type=float, default=None, help="enable cosine LR decay down to this floor")
    parser.add_argument("--warmup-iters", type=int, default=0, help="linear LR warmup iterations (iterations 1..N)")
    parser.add_argument("--reset-optimizer", action="store_true", help="discard optimizer state when resuming checkpoint")
    parser.add_argument("--pretrain-cache", type=Path, default=None, help="optional pretrain .pt cache for replay mixing")
    parser.add_argument("--pretrain-mix", type=float, default=0.0, help="fraction of each RL batch sampled from pretrain cache")
    parser.add_argument("--pretrain-max-samples", type=int, default=250_000, help="cap pretrain mix samples kept in RAM")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.0, help="EMA shadow weight decay per iteration (e.g. 0.99)")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/chess_rtx4050.pt"))
    parser.add_argument("--replay-path", type=Path, default=None, help="optional replay buffer snapshot path")
    parser.add_argument("--log-file", type=Path, default=None, help="append unbuffered training/eval logs to file")
    parser.add_argument("--save-replay-every", type=int, default=5, help="save replay snapshot every N iterations (0 disables)")
    parser.add_argument("--eval-every", type=int, default=0, help="evaluate against greedy/UCI every N iterations (0 disables)")
    parser.add_argument("--eval-games", type=int, default=16, help="number of games per periodic evaluation")
    parser.add_argument("--eval-simulations", type=int, default=64, help="MCTS simulations per move during evaluation")
    parser.add_argument("--eval-uci-engine", type=str, default=None, help="optional UCI engine path (e.g. stockfish)")
    parser.add_argument("--eval-uci-elo", type=int, default=1320, help="UCI_Elo limit during periodic evaluation")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--device", default=None, help="cuda, cpu, or auto-detect")
    parser.add_argument("--no-amp", action="store_true", help="disable CUDA mixed precision")
    parser.add_argument("--bf16", action="store_true", help="use bfloat16 autocast on CUDA (great on H100/Ada)")
    parser.add_argument("--channels-last", action="store_true", help="use channels_last memory format on CUDA")
    parser.add_argument("--compile", action="store_true", help="compile training model with torch.compile(dynamic=True)")
    parser.add_argument("--cuda-graphs", action="store_true", help="use bucketed CUDA graphs for Python-callback inference")
    parser.add_argument("--no-tree-reuse", action="store_true", help="disable MCTS subtree reuse between moves")
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.iterations < 1 or args.games_per_iteration < 1 or args.simulations < 1 or args.self_play_batch < 1:
        raise SystemExit("iterations, games-per-iteration, self-play-batch, and simulations must be positive")
    if args.max_plies < 1 or args.batch_size < 1 or args.training_steps < 1:
        raise SystemExit("max-plies, batch-size, and training-steps must be positive")

    set_seed(args.seed)
    if args.workers > 0:
        torch.set_num_threads(1)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda" and not args.no_amp
    amp_dtype = torch.bfloat16 if (amp and args.bf16) else torch.float16
    use_channels_last = args.channels_last and device.type == "cuda"
    use_cuda_graphs = args.cuda_graphs and device.type == "cuda" and not args.cpp_jit
    replay_path = args.replay_path or default_replay_path(args.checkpoint)

    log_fh: Optional[TextIO] = None
    if args.log_file is not None:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        log_fh = args.log_file.open("a", encoding="utf-8", buffering=1)

    start_iteration = 1
    total_games = 0
    checkpoint = None
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        ckpt_cfg = checkpoint.get("config", {})
        if ckpt_cfg:
            args.channels = int(ckpt_cfg.get("channels", args.channels))
            args.blocks = int(ckpt_cfg.get("blocks", args.blocks))
            args.se = bool(ckpt_cfg.get("se", ckpt_cfg.get("use_se", args.se)))
            args.bn = bool(ckpt_cfg.get("bn", ckpt_cfg.get("use_bn", args.bn)))
            args.conv_policy = bool(ckpt_cfg.get("conv_policy", args.conv_policy))
            args.wdl = bool(ckpt_cfg.get("wdl", ckpt_cfg.get("wdl_value", args.wdl)))

    raw_network = ChessNetwork(
        channels=args.channels,
        blocks=args.blocks,
        use_se=args.se,
        use_bn=args.bn,
        conv_policy=args.conv_policy,
        wdl_value=args.wdl,
    ).to(device)
    optimizer = torch.optim.AdamW(raw_network.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and amp_dtype == torch.float16)

    if checkpoint is not None:
        raw_network.load_state_dict(checkpoint["model"])
        ckpt_iter = int(checkpoint.get("iteration", 0))
        should_reset_opt = args.reset_optimizer or (ckpt_iter == 0)
        if "optimizer" in checkpoint and not should_reset_opt:
            optimizer.load_state_dict(checkpoint["optimizer"])
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate
        elif "optimizer" in checkpoint and should_reset_opt:
            _log_line("resetting optimizer state for RL transition", log_fh)
        start_iteration = ckpt_iter + 1
        total_games = int(checkpoint.get("total_games", 0))
        _log_line(f"resumed={args.resume} next_iteration={start_iteration} total_games={total_games}", log_fh)

    train_module = TrainForwardWrapper(raw_network)
    train_network = prepare_network(
        train_module,
        device=device,
        channels_last=use_channels_last,
        compile_model=args.compile,
    )
    if use_cuda_graphs:
        eval_network: torch.nn.Module = BucketedCUDAGraphNetwork(
            raw_network,
            device=device,
            amp=amp,
            amp_dtype=amp_dtype,
            channels_last=use_channels_last,
        )
    else:
        eval_network = prepare_network(
            raw_network,
            device=device,
            channels_last=use_channels_last,
            compile_model=False,
        )

    ema: Optional[EMAWeights] = None
    if args.ema_decay > 0.0:
        ema = EMAWeights(raw_network, decay=args.ema_decay, channels_last=use_channels_last)
        if checkpoint is not None and "ema_model" in checkpoint:
            ema.net.load_state_dict(checkpoint["ema_model"])
            ema.updates = int(checkpoint.get("ema_updates", 0))

    replay = FlatReplayBuffer(max_capacity=args.replay_size)
    if args.resume is not None and replay_path.exists():
        loaded_replay = torch.load(replay_path, map_location="cpu", weights_only=False)
        replay.load_state_dict(loaded_replay)
        _log_line(f"loaded_replay={replay_path} samples={len(replay)}", log_fh)

    pretrain_mix_buf: Optional[PretrainMixBuffer] = None
    if args.pretrain_cache is not None and args.pretrain_mix > 0.0:
        if not args.pretrain_cache.exists():
            raise SystemExit(f"pretrain cache not found: {args.pretrain_cache}")
        pretrain_mix_buf = PretrainMixBuffer(
            args.pretrain_cache,
            max_samples=args.pretrain_max_samples,
            seed=args.seed,
        )
        _log_line(
            f"loaded_pretrain_mix={args.pretrain_cache} samples={len(pretrain_mix_buf):,} mix={args.pretrain_mix:.2f}",
            log_fh,
        )

    parameters = sum(p.numel() for p in raw_network.parameters())
    _log_line(
        f"device={device} amp={amp}({amp_dtype}) channels_last={use_channels_last} compile={args.compile} "
        f"cuda_graphs={use_cuda_graphs} cpp_mcts={args.cpp_mcts} cpp_jit={args.cpp_jit} "
        f"channels={args.channels} blocks={args.blocks} se={args.se} bn={args.bn} "
        f"conv_policy={args.conv_policy} wdl={args.wdl} workers={args.workers} playout_cap={args.playout_cap_prob} "
        f"fpu={args.fpu_reduction} forced_k={args.forced_playouts} prune={args.policy_pruning} "
        f"surprise={args.surprise_weight} ema={args.ema_decay} resign={args.resign_threshold} "
        f"warmup={args.warmup_iters} pretrain_mix={args.pretrain_mix} network_parameters={parameters:,}",
        log_fh,
    )

    end_iteration = start_iteration + args.iterations - 1
    server: Optional[PersistentSelfPlayServer] = None
    if args.workers > 0 and not args.cpp_mcts:
        server = PersistentSelfPlayServer(
            num_workers=args.workers,
            max_concurrent_games=args.self_play_batch,
            device=device,
            amp=amp,
            amp_dtype=amp_dtype,
            channels_last=use_channels_last,
            target_eval_batch=args.target_eval_batch,
            batch_coalesce_ms=args.batch_coalesce_ms,
        )

    try:
        for iteration in range(start_iteration, start_iteration + args.iterations):
            started = time.time()
            eval_network.eval()
            new_samples = 0
            white_wins = 0
            black_wins = 0
            draws = 0
            resigns = 0
            max_ply_truncs = 0

            def on_game_done(
                game_idx: int, samples: Sequence[Tuple], winner: Optional[chess.Color], reason: str
            ) -> None:
                nonlocal new_samples, white_wins, black_wins, draws, resigns, max_ply_truncs
                replay.extend_samples(samples, surprise_weight=args.surprise_weight)
                new_samples += len(samples)
                if reason == "resign":
                    resigns += 1
                if winner is chess.WHITE:
                    white_wins += 1
                elif winner is chess.BLACK:
                    black_wins += 1
                else:
                    draws += 1
                    if reason == "max_plies":
                        max_ply_truncs += 1

            if args.cpp_mcts:
                from .cpp_backend import cpp_self_play_pool

                cpp_self_play_pool(
                    network=eval_network,
                    num_games=args.games_per_iteration,
                    concurrent_games=args.self_play_batch,
                    num_workers=max(1, args.workers),
                    simulations=args.simulations,
                    device=device,
                    temperature_moves=args.temperature_moves,
                    temperature=args.temperature,
                    max_plies=args.max_plies,
                    amp=amp,
                    amp_dtype=amp_dtype,
                    channels_last=use_channels_last,
                    tree_reuse=not args.no_tree_reuse,
                    playout_cap_prob=args.playout_cap_prob,
                    fast_simulations=args.fast_simulations,
                    resign_threshold=args.resign_threshold,
                    resign_plies=args.resign_plies,
                    resign_disable_prob=args.resign_disable_prob,
                    fpu_reduction=args.fpu_reduction,
                    forced_playouts_k=args.forced_playouts,
                    policy_pruning=args.policy_pruning,
                    random_opening_plies=args.random_opening_plies,
                    random_opening_prob=args.random_opening_prob,
                    target_eval_batch=args.target_eval_batch,
                    batch_coalesce_ms=args.batch_coalesce_ms,
                    use_cpp_jit=args.cpp_jit,
                    seed=args.seed + iteration * 10007,
                    on_game_finished=on_game_done,
                )
            elif server is not None:
                server.run_iteration(
                    network=eval_network,
                    num_games=args.games_per_iteration,
                    concurrent_games=args.self_play_batch,
                    simulations=args.simulations,
                    temperature_moves=args.temperature_moves,
                    temperature=args.temperature,
                    max_plies=args.max_plies,
                    tree_reuse=not args.no_tree_reuse,
                    playout_cap_prob=args.playout_cap_prob,
                    fast_simulations=args.fast_simulations,
                    resign_threshold=args.resign_threshold,
                    resign_plies=args.resign_plies,
                    resign_disable_prob=args.resign_disable_prob,
                    fpu_reduction=args.fpu_reduction,
                    base_seed=args.seed + iteration * 10007,
                    on_game_finished=on_game_done,
                )
            else:
                self_play_pool(
                    network=eval_network,
                    num_games=args.games_per_iteration,
                    concurrent_games=args.self_play_batch,
                    simulations=args.simulations,
                    device=device,
                    temperature_moves=args.temperature_moves,
                    temperature=args.temperature,
                    max_plies=args.max_plies,
                    amp=amp,
                    amp_dtype=amp_dtype,
                    tree_reuse=not args.no_tree_reuse,
                    playout_cap_prob=args.playout_cap_prob,
                    fast_simulations=args.fast_simulations,
                    resign_threshold=args.resign_threshold,
                    resign_plies=args.resign_plies,
                    resign_disable_prob=args.resign_disable_prob,
                    fpu_reduction=args.fpu_reduction,
                    channels_last=use_channels_last,
                    on_game_finished=on_game_done,
                )

            total_games += args.games_per_iteration
            self_play_sec = time.time() - started

            if not replay:
                _log_line(f"iteration={iteration} total_games={total_games} replay=0 (skipped training step)", log_fh)
                continue

            cur_lr = _compute_iteration_lr(
                args.learning_rate,
                args.lr_min,
                iteration,
                end_iteration,
                warmup_iters=args.warmup_iters,
            )
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            max_steps_for_replay = max(16, int((len(replay) * args.max_epochs_per_iter) // max(1, args.batch_size)))
            effective_steps = min(args.training_steps, max_steps_for_replay)
            train_started = time.time()
            total, policy, value = train_on_replay(
                train_network,
                optimizer,
                replay,
                device,
                args.batch_size,
                effective_steps,
                amp,
                amp_dtype,
                scaler,
                channels_last=use_channels_last,
                pretrain_mix_buf=pretrain_mix_buf,
                pretrain_mix=args.pretrain_mix,
            )
            if ema is not None:
                ema.update(raw_network)
            train_sec = time.time() - train_started
            save_checkpoint(args.checkpoint, raw_network, optimizer, iteration, args, total_games, ema=ema)
            if args.save_replay_every > 0 and iteration % args.save_replay_every == 0:
                save_replay(replay_path, replay)

            avg_samples = new_samples / args.games_per_iteration
            _log_line(
                f"iteration={iteration} total_games={total_games} samples={new_samples} avg_rec={avg_samples:.1f} "
                f"W/D/B={white_wins}/{draws}/{black_wins} resign={resigns} trunc={max_ply_truncs} "
                f"replay={len(replay)} steps={effective_steps} lr={cur_lr:.2e} "
                f"loss={total:.4f} policy={policy:.4f} value={value:.4f} "
                f"sp_sec={self_play_sec:.1f} tr_sec={train_sec:.1f} total_sec={time.time() - started:.1f}",
                log_fh,
            )

            if args.eval_every > 0 and iteration % args.eval_every == 0:
                eval_src = ema.net if ema is not None else raw_network
                _run_periodic_eval(
                    eval_net=eval_src,
                    device=device,
                    amp=amp,
                    amp_dtype=amp_dtype,
                    channels_last=use_channels_last,
                    fpu_reduction=args.fpu_reduction,
                    args=args,
                    iteration=iteration,
                    log_fh=log_fh,
                )
    except KeyboardInterrupt:
        if replay:
            _log_line(f"\nInterrupted; saving replay snapshot to {replay_path}...", log_fh)
            save_replay(replay_path, replay)
        raise
    finally:
        if server is not None:
            server.close()
        if log_fh is not None:
            log_fh.close()


if __name__ == "__main__":
    main()

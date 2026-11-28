"""Persistent multiprocess CPU self-play workers with coalesced GPU inference."""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import Connection
from multiprocessing.shared_memory import SharedMemory
import queue
import random
import time
from typing import Callable, List, Optional, Sequence, Tuple

import chess
import numpy as np
import torch
from torch import nn

from .engine import ACTION_SIZE, CompactSample, INPUT_CHANNELS, self_play_pool

# Theoretical maximum legal moves in any standard chess position is 218.
MAX_LEGAL_ACTIONS = 256


def _worker_main(
    worker_id: int,
    max_batch: int,
    in_obs_shm_name: str,
    in_legal_shm_name: str,
    in_len_shm_name: str,
    out_priors_shm_name: str,
    out_values_shm_name: str,
    cmd_conn: Connection,
    pipe_conn: Connection,
    req_queue: mp.Queue,
    result_queue: mp.Queue,
) -> None:
    torch.set_num_threads(1)

    in_obs_shm = SharedMemory(name=in_obs_shm_name)
    in_legal_shm = SharedMemory(name=in_legal_shm_name)
    in_len_shm = SharedMemory(name=in_len_shm_name)
    out_priors_shm = SharedMemory(name=out_priors_shm_name)
    out_values_shm = SharedMemory(name=out_values_shm_name)

    in_obs = np.ndarray((max_batch, INPUT_CHANNELS, 8, 8), dtype=np.float16, buffer=in_obs_shm.buf)
    in_legal = np.ndarray((max_batch, MAX_LEGAL_ACTIONS), dtype=np.int16, buffer=in_legal_shm.buf)
    in_len = np.ndarray((max_batch,), dtype=np.int16, buffer=in_len_shm.buf)
    out_priors = np.ndarray((max_batch, MAX_LEGAL_ACTIONS), dtype=np.float16, buffer=out_priors_shm.buf)
    out_values = np.ndarray((max_batch,), dtype=np.float32, buffer=out_values_shm.buf)

    def remote_eval_legal(
        encoded: torch.Tensor, legal_lists: Sequence[List[int]]
    ) -> Tuple[List[List[float]], List[float]]:
        n = int(encoded.shape[0])
        in_obs[:n] = encoded.numpy()
        for row_idx, legal in enumerate(legal_lists):
            n_legal = len(legal)
            if n_legal > MAX_LEGAL_ACTIONS:
                raise RuntimeError(f"position has {n_legal} legal moves > MAX_LEGAL_ACTIONS={MAX_LEGAL_ACTIONS}")
            in_len[row_idx] = n_legal
            if n_legal > 0:
                in_legal[row_idx, :n_legal] = legal
        req_queue.put(("eval", worker_id, n))
        pipe_conn.recv()
        priors_out = [
            out_priors[row_idx, : len(legal_lists[row_idx])].tolist()
            for row_idx in range(n)
        ]
        values_out = out_values[:n].tolist()
        return priors_out, values_out

    def on_done(
        game_idx: int, samples: List[CompactSample], winner: Optional[chess.Color], reason: str
    ) -> None:
        packed = [
            (obs.numpy(), l_idx.numpy(), l_p.numpy(), float(val))
            for obs, l_idx, l_p, val in samples
        ]
        result_queue.put((packed, winner, reason))

    try:
        while True:
            try:
                cmd = cmd_conn.recv()
            except EOFError:
                break
            if not cmd or cmd[0] == "stop":
                break
            if cmd[0] != "run":
                raise RuntimeError(f"unknown worker command: {cmd[0]}")
            (
                _,
                num_games,
                concurrent_games,
                simulations,
                temperature_moves,
                temperature,
                max_plies,
                tree_reuse,
                playout_cap_prob,
                fast_simulations,
                resign_threshold,
                resign_plies,
                resign_disable_prob,
                fpu_reduction,
                seed,
            ) = cmd
            random.seed(seed)
            torch.manual_seed(seed)
            try:
                self_play_pool(
                    network=None,
                    num_games=num_games,
                    concurrent_games=concurrent_games,
                    simulations=simulations,
                    device="cpu",
                    temperature_moves=temperature_moves,
                    temperature=temperature,
                    max_plies=max_plies,
                    amp=False,
                    tree_reuse=tree_reuse,
                    playout_cap_prob=playout_cap_prob,
                    fast_simulations=fast_simulations,
                    resign_threshold=resign_threshold,
                    resign_plies=resign_plies,
                    resign_disable_prob=resign_disable_prob,
                    fpu_reduction=fpu_reduction,
                    batch_legal_evaluator=remote_eval_legal,
                    on_game_finished=on_done,
                )
            finally:
                req_queue.put(("done", worker_id, 0))
    finally:
        for conn in (cmd_conn, pipe_conn):
            try:
                conn.close()
            except Exception:
                pass
        for shm in (in_obs_shm, in_legal_shm, in_len_shm, out_priors_shm, out_values_shm):
            try:
                shm.close()
            except Exception:
                pass


class PersistentSelfPlayServer:
    """Persistent CPU worker pool sharing a coalesced GPU inference loop across iterations."""

    def __init__(
        self,
        num_workers: int,
        max_concurrent_games: int,
        device: torch.device,
        amp: bool = True,
        amp_dtype: torch.dtype = torch.float16,
        channels_last: bool = False,
        target_eval_batch: int = 512,
        batch_coalesce_ms: float = 1.0,
    ) -> None:
        self.num_workers = max(1, num_workers)
        self.max_batch_per_worker = max(1, (max_concurrent_games + self.num_workers - 1) // self.num_workers)
        self.device = device
        self.amp = amp and device.type == "cuda"
        self.amp_dtype = amp_dtype
        self.channels_last = channels_last and device.type == "cuda"
        self.target_eval_batch = max(1, target_eval_batch)
        self.batch_coalesce_ms = max(0.0, float(batch_coalesce_ms))

        ctx = mp.get_context("spawn")
        self.req_queue: mp.Queue = ctx.Queue()
        self.result_queue: mp.Queue = ctx.Queue()

        self._shms: List[SharedMemory] = []
        self._cmd_conns: List[Connection] = []
        self._pipe_conns: List[Connection] = []
        self._workers: List[mp.Process] = []
        self._in_obs: List[np.ndarray] = []
        self._in_legal: List[np.ndarray] = []
        self._in_len: List[np.ndarray] = []
        self._out_priors: List[np.ndarray] = []
        self._out_values: List[np.ndarray] = []
        self._closed = False

        max_b = self.max_batch_per_worker
        in_obs_bytes = max_b * INPUT_CHANNELS * 8 * 8 * 2
        in_legal_bytes = max_b * MAX_LEGAL_ACTIONS * 2
        in_len_bytes = max_b * 2
        out_priors_bytes = max_b * MAX_LEGAL_ACTIONS * 2
        out_values_bytes = max_b * 4

        try:
            for wid in range(self.num_workers):
                obs_shm = SharedMemory(create=True, size=in_obs_bytes)
                legal_shm = SharedMemory(create=True, size=in_legal_bytes)
                len_shm = SharedMemory(create=True, size=in_len_bytes)
                priors_shm = SharedMemory(create=True, size=out_priors_bytes)
                values_shm = SharedMemory(create=True, size=out_values_bytes)
                self._shms.extend((obs_shm, legal_shm, len_shm, priors_shm, values_shm))

                self._in_obs.append(np.ndarray((max_b, INPUT_CHANNELS, 8, 8), dtype=np.float16, buffer=obs_shm.buf))
                self._in_legal.append(np.ndarray((max_b, MAX_LEGAL_ACTIONS), dtype=np.int16, buffer=legal_shm.buf))
                self._in_len.append(np.ndarray((max_b,), dtype=np.int16, buffer=len_shm.buf))
                self._out_priors.append(np.ndarray((max_b, MAX_LEGAL_ACTIONS), dtype=np.float16, buffer=priors_shm.buf))
                self._out_values.append(np.ndarray((max_b,), dtype=np.float32, buffer=values_shm.buf))

                cmd_parent, cmd_child = ctx.Pipe()
                eval_parent, eval_child = ctx.Pipe()
                self._cmd_conns.append(cmd_parent)
                self._pipe_conns.append(eval_parent)

                proc = ctx.Process(
                    target=_worker_main,
                    args=(
                        wid,
                        max_b,
                        obs_shm.name,
                        legal_shm.name,
                        len_shm.name,
                        priors_shm.name,
                        values_shm.name,
                        cmd_child,
                        eval_child,
                        self.req_queue,
                        self.result_queue,
                    ),
                )
                proc.start()
                cmd_child.close()
                eval_child.close()
                self._workers.append(proc)
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "PersistentSelfPlayServer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for conn in self._cmd_conns:
            try:
                conn.send(("stop",))
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        for conn in self._pipe_conns:
            try:
                conn.close()
            except Exception:
                pass
        for proc in self._workers:
            proc.join(timeout=3)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2)
        for shm in self._shms:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass

    def _eval_batch_on_device(self, network: nn.Module, eval_reqs: Sequence[Tuple[int, int]]) -> None:
        if len(eval_reqs) == 1:
            wid, n = eval_reqs[0]
            obs_np = self._in_obs[wid][:n]
            legal_np = self._in_legal[wid][:n]
            lens_np = self._in_len[wid][:n]
        else:
            obs_np = np.concatenate([self._in_obs[wid][:n] for wid, n in eval_reqs], axis=0)
            legal_np = np.concatenate([self._in_legal[wid][:n] for wid, n in eval_reqs], axis=0)
            lens_np = np.concatenate([self._in_len[wid][:n] for wid, n in eval_reqs], axis=0)

        max_l = max(1, int(lens_np.max()))
        obs_t = torch.from_numpy(obs_np)
        legal_t = torch.from_numpy(legal_np[:, :max_l].astype(np.int64, copy=False))
        lens_t = torch.from_numpy(lens_np.astype(np.int64, copy=False))

        if self.device.type == "cuda":
            obs_t = obs_t.pin_memory().to(self.device, non_blocking=True)
            if not self.amp:
                obs_t = obs_t.float()
            if self.channels_last:
                obs_t = obs_t.to(memory_format=torch.channels_last)
            legal_t = legal_t.pin_memory().to(self.device, non_blocking=True)
            lens_t = lens_t.pin_memory().to(self.device, non_blocking=True)
        else:
            obs_t = obs_t.to(self.device).float()
            legal_t = legal_t.to(self.device)
            lens_t = lens_t.to(self.device)

        with torch.inference_mode():
            autocast = (
                torch.autocast("cuda", dtype=self.amp_dtype)
                if self.amp
                else torch.autocast("cpu", enabled=False)
            )
            with autocast:
                logits, values = network(obs_t)

            gathered = torch.gather(logits.float(), 1, legal_t)
            col_idx = torch.arange(max_l, device=gathered.device).unsqueeze(0)
            valid_mask = col_idx < lens_t.unsqueeze(1)
            gathered = gathered.masked_fill(~valid_mask, float("-inf"))
            priors = torch.softmax(gathered, dim=1)
            priors = torch.nan_to_num(torch.where(valid_mask, priors, 0.0), nan=0.0)

        priors_np = priors.to(torch.float16).cpu().numpy()
        values_np = values.float().cpu().numpy()

        cursor = 0
        for wid, n in eval_reqs:
            self._out_priors[wid][:n, :max_l] = priors_np[cursor : cursor + n]
            self._out_values[wid][:n] = values_np[cursor : cursor + n]
            cursor += n
            self._pipe_conns[wid].send(max_l)

    def run_iteration(
        self,
        network: nn.Module,
        num_games: int,
        concurrent_games: int,
        simulations: int,
        temperature_moves: int = 24,
        temperature: float = 1.0,
        max_plies: int = 300,
        tree_reuse: bool = True,
        playout_cap_prob: float = 1.0,
        fast_simulations: Optional[int] = None,
        resign_threshold: Optional[float] = None,
        resign_plies: int = 3,
        resign_disable_prob: float = 0.1,
        fpu_reduction: float = 0.25,
        base_seed: int = 7,
        on_game_finished: Optional[Callable[[int, List[CompactSample], Optional[chess.Color], str], None]] = None,
    ) -> List[List[CompactSample]]:
        if self._closed:
            raise RuntimeError("PersistentSelfPlayServer is closed")
        if num_games < 1:
            return []

        games_per_worker = [
            num_games // self.num_workers + (1 if i < num_games % self.num_workers else 0)
            for i in range(self.num_workers)
        ]
        conc_per_worker = min(
            self.max_batch_per_worker,
            max(1, (concurrent_games + self.num_workers - 1) // self.num_workers),
        )

        active_workers = 0
        for wid, g_count in enumerate(games_per_worker):
            if g_count <= 0:
                continue
            active_workers += 1
            self._cmd_conns[wid].send(
                (
                    "run",
                    g_count,
                    min(conc_per_worker, g_count),
                    simulations,
                    temperature_moves,
                    temperature,
                    max_plies,
                    tree_reuse,
                    playout_cap_prob,
                    fast_simulations,
                    resign_threshold,
                    resign_plies,
                    resign_disable_prob,
                    fpu_reduction,
                    base_seed + wid * 1009,
                )
            )

        network.eval()
        completed_games: List[List[CompactSample]] = []

        def _drain_results() -> None:
            while True:
                try:
                    packed, winner, reason = self.result_queue.get_nowait()
                except queue.Empty:
                    break
                samples: List[CompactSample] = [
                    (torch.from_numpy(o), torch.from_numpy(li), torch.from_numpy(lp), val)
                    for o, li, lp, val in packed
                ]
                idx = len(completed_games)
                completed_games.append(samples)
                if on_game_finished is not None:
                    on_game_finished(idx, samples, winner, reason)

        while active_workers > 0:
            _drain_results()
            try:
                first = self.req_queue.get(timeout=0.5)
            except queue.Empty:
                for proc in self._workers:
                    if not proc.is_alive() and proc.exitcode not in (0, None):
                        raise RuntimeError(f"self-play worker exited with code {proc.exitcode}")
                continue

            pending = [first]
            seen_eval_wids = {first[1]} if first[0] == "eval" else set()
            total_batch = first[2] if first[0] == "eval" else 0

            while total_batch < self.target_eval_batch:
                try:
                    nxt = self.req_queue.get_nowait()
                except queue.Empty:
                    break
                pending.append(nxt)
                if nxt[0] == "eval":
                    total_batch += nxt[2]
                    seen_eval_wids.add(nxt[1])

            if (
                self.batch_coalesce_ms > 0.0
                and active_workers > 1
                and len(seen_eval_wids) < active_workers
                and total_batch < self.target_eval_batch
            ):
                deadline = time.perf_counter() + self.batch_coalesce_ms / 1000.0
                while len(seen_eval_wids) < active_workers and total_batch < self.target_eval_batch:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0.0:
                        break
                    try:
                        nxt = self.req_queue.get(timeout=remaining)
                    except queue.Empty:
                        break
                    pending.append(nxt)
                    if nxt[0] == "eval":
                        total_batch += nxt[2]
                        seen_eval_wids.add(nxt[1])

            eval_reqs: List[Tuple[int, int]] = []
            for kind, wid, n in pending:
                if kind == "done":
                    active_workers -= 1
                else:
                    eval_reqs.append((wid, n))

            if eval_reqs:
                self._eval_batch_on_device(network, eval_reqs)

        while len(completed_games) < num_games:
            _drain_results()
            if len(completed_games) < num_games:
                for proc in self._workers:
                    if not proc.is_alive() and proc.exitcode not in (0, None):
                        raise RuntimeError(f"self-play worker exited with code {proc.exitcode}")
                time.sleep(0.002)

        return completed_games


def parallel_self_play_pool(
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
    tree_reuse: bool = True,
    playout_cap_prob: float = 1.0,
    fast_simulations: Optional[int] = None,
    resign_threshold: Optional[float] = None,
    resign_plies: int = 3,
    resign_disable_prob: float = 0.1,
    fpu_reduction: float = 0.25,
    channels_last: bool = False,
    target_eval_batch: int = 512,
    batch_coalesce_ms: float = 1.0,
    base_seed: int = 7,
    on_game_finished: Optional[Callable[[int, List[CompactSample], Optional[chess.Color], str], None]] = None,
) -> List[List[CompactSample]]:
    """Run ``num_workers`` CPU self-play processes sharing one batched GPU inference loop."""
    if num_games < 1:
        return []
    with PersistentSelfPlayServer(
        num_workers=min(num_workers, num_games),
        max_concurrent_games=concurrent_games,
        device=device,
        amp=amp,
        amp_dtype=amp_dtype,
        channels_last=channels_last,
        target_eval_batch=target_eval_batch,
        batch_coalesce_ms=batch_coalesce_ms,
    ) as server:
        return server.run_iteration(
            network=network,
            num_games=num_games,
            concurrent_games=concurrent_games,
            simulations=simulations,
            temperature_moves=temperature_moves,
            temperature=temperature,
            max_plies=max_plies,
            tree_reuse=tree_reuse,
            playout_cap_prob=playout_cap_prob,
            fast_simulations=fast_simulations,
            resign_threshold=resign_threshold,
            resign_plies=resign_plies,
            resign_disable_prob=resign_disable_prob,
            fpu_reduction=fpu_reduction,
            base_seed=base_seed,
            on_game_finished=on_game_finished,
        )

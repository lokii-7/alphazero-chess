"""Comprehensive tests for Chess AlphaZero core logic, C++ MCTS/PGN, WDL/ConvPolicy/BN, and FlatReplay."""

from __future__ import annotations

import io
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
import zipfile

import chess
import chess.pgn
import torch
import torch.nn.functional as F

from Chess.cpp_backend import cpp_self_play_pool, get_cpp_extension
from Chess.engine import (
    ACTION_SIZE,
    INPUT_CHANNELS,
    MCTS,
    BucketedCUDAGraphNetwork,
    ChessNetwork,
    ChessState,
    EMAWeights,
    MoveEncoder,
    Node,
    TrainForwardWrapper,
    _masked_softmax_row,
    prepare_network,
    self_play_pool,
    unwrap_network,
)
from Chess.evaluate import load_network, play_match
from Chess.parallel import PersistentSelfPlayServer, parallel_self_play_pool
from Chess.train import (
    FlatReplayBuffer,
    PretrainMixBuffer,
    _build_batch_tensors,
    _compute_iteration_lr,
    train_on_replay,
)


class ChessCoreTests(unittest.TestCase):
    def test_move_encoder_roundtrip_special_moves(self) -> None:
        fens = [
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 3",
            "1n2n3/2P5/8/8/8/8/8/4K2k w - - 0 1",
            "4k2K/8/8/8/8/8/2p5/1N2N3 b - - 0 1",
        ]
        for fen in fens:
            board = chess.Board(fen)
            legal = list(board.legal_moves)
            encoded = [MoveEncoder.encode(m, board.turn) for m in legal]
            self.assertEqual(len(encoded), len(set(encoded)))
            self.assertEqual(encoded, MoveEncoder.legal_actions(board))
            for move, action in zip(legal, encoded):
                decoded = MoveEncoder.decode(action, board)
                self.assertEqual(decoded, move)

    def test_terminal_states_and_draw_rules(self) -> None:
        st = ChessState.initial()
        for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
            st = st.apply_move(chess.Move.from_uci(uci))
        self.assertTrue(st.terminal)
        self.assertEqual(st.outcome_for(chess.BLACK), 1.0)
        self.assertEqual(st.outcome_for(chess.WHITE), -1.0)
        self.assertEqual(st.terminal_value(), -1.0)

        stale = ChessState(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"))
        self.assertTrue(stale.terminal)
        self.assertEqual(stale.outcome_for(chess.WHITE), 0.0)
        self.assertEqual(stale.outcome_for(chess.BLACK), 0.0)

        insuff = ChessState(chess.Board("8/8/4k3/8/8/4K1N1/8/8 w - - 0 1"))
        self.assertTrue(insuff.terminal)
        self.assertEqual(insuff.terminal_value(), 0.0)

        fifty = ChessState(chess.Board("8/8/4k3/8/8/4K2R/8/8 w - - 100 60"))
        self.assertTrue(fifty.terminal)
        self.assertEqual(fifty.terminal_value(), 0.0)

        rep = ChessState.initial()
        cycle = ("g1f3", "g8f6", "f3g1", "f6g8")
        for _ in range(2):
            for uci in cycle:
                self.assertFalse(rep.terminal)
                rep = rep.apply_move(chess.Move.from_uci(uci))
        self.assertTrue(rep.terminal)
        self.assertEqual(rep.terminal_value(), 0.0)

    def test_encode_matches_board_pieces_and_meta(self) -> None:
        board = chess.Board("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 2")
        st = ChessState(board)
        enc = st.encode()
        enc_half = st.encode_half()
        self.assertEqual(enc.shape, (INPUT_CHANNELS, 8, 8))
        self.assertEqual(enc.dtype, torch.float32)
        self.assertEqual(enc_half.dtype, torch.float16)
        self.assertTrue(torch.allclose(enc, enc_half.float(), atol=1e-3))

        own_non_king = float((board.occupied_co[chess.BLACK] & ~board.kings).bit_count())
        opp_non_king = float((board.occupied_co[chess.WHITE] & ~board.kings).bit_count())
        self.assertAlmostEqual(float(enc[96 + 18, 0, 0]), min(own_non_king / 15.0, 1.0), places=5)
        self.assertAlmostEqual(float(enc[96 + 19, 0, 0]), min(opp_non_king / 15.0, 1.0), places=5)
        self.assertEqual(float(enc[96 + 9, 0, 0]), 0.0)
        self.assertEqual(float(enc[96 + 4].sum().item()), 1.0)

    def test_existing_checkpoint_compatibility(self) -> None:
        ckpt_path = Path("checkpoints/chess_rtx4050.pt")
        if not ckpt_path.exists():
            self.skipTest("checkpoints/chess_rtx4050.pt not present")
        device = torch.device("cpu")
        net, cfg = load_network(ckpt_path, device)
        self.assertGreater(int(cfg.get("_iteration", 0)), 0)
        mcts = MCTS(net, simulations=4, device=device, amp=False)
        root = mcts.search(ChessState.initial(), add_root_noise=False)
        legal, probs = root.visit_probs_compact(0.0)
        self.assertEqual(len(legal), 20)
        self.assertAlmostEqual(sum(probs), 1.0, places=5)


class CppEngineTests(unittest.TestCase):
    def test_cpp_pin_aware_perft_exact_counts(self) -> None:
        ext = get_cpp_extension()
        cases = [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 197281),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238),
            ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467),
        ]
        for fen, depth, expected in cases:
            self.assertEqual(ext.perft(fen, depth), expected)

    def test_cpp_play_actions_history_repetition_and_encoding(self) -> None:
        ext = get_cpp_extension()
        rng = random.Random(2026)

        for _ in range(10):
            py_st = ChessState.initial()
            actions = []
            for _ in range(24):
                if py_st.terminal:
                    break
                act = rng.choice(py_st.legal_actions())
                actions.append(act)
                py_st = py_st.apply(act)
                cpp_obs, cpp_legal, cpp_term, _ = ext.play_actions(actions)
                self.assertEqual(cpp_term, py_st.terminal)
                self.assertEqual(sorted(cpp_legal), sorted(py_st.legal_actions()))
                self.assertLess((cpp_obs - py_st.encode()).abs().max().item(), 1e-3)

        py_rep = ChessState.initial()
        rep_actions = []
        for _ in range(2):
            for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
                act = MoveEncoder.encode(chess.Move.from_uci(uci), py_rep.current_player)
                rep_actions.append(act)
                py_rep = py_rep.apply(act)
        cpp_obs, _, cpp_term, cpp_winner = ext.play_actions(rep_actions)
        self.assertTrue(cpp_term)
        self.assertEqual(cpp_winner, -1)
        self.assertLess((cpp_obs - py_rep.encode()).abs().max().item(), 1e-3)

    def test_cpp_pgn_parser_matches_python_chess(self) -> None:
        ext = get_cpp_extension()
        pgn_sample = (
            '[Event "Rated"]\n'
            '[WhiteElo "2350"]\n'
            '[BlackElo "2410"]\n'
            '[Result "1-0"]\n\n'
            "1. e4 { [%eval 0.25] [%clk 0:03:00] } e5 (1... c5 2. Nf3) 2. Nf3 Nc6 "
            "3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. d4 exd4 7. e5 Ne4 8. Nxd4 Nc5 "
            "9. Nxc6 dxc6 10. Qxd8+ Bxd8 11. Bb3 Nxb3 12. axb3 O-O 1-0\n"
        )
        cs, ca, cv = ext.parse_pgn_batch([pgn_sample], 2000, 2, 1, 100, 2)
        game = chess.pgn.read_game(io.StringIO(pgn_sample))
        st = ChessState.initial()
        py_samples = []
        for ply, mv in enumerate(game.mainline_moves()):
            if ply >= 2:
                py_samples.append(
                    (st.encode().half(), MoveEncoder.encode(mv, st.current_player), 1.0 if st.current_player == chess.WHITE else -1.0)
                )
            st = st.apply_move(mv)
        self.assertEqual(len(ca), len(py_samples))
        for idx, (po, pa, pv) in enumerate(py_samples):
            self.assertEqual(int(ca[idx]), pa)
            self.assertAlmostEqual(float(cv[idx]), pv, places=5)
            self.assertLess((cs[idx].float() - po.float()).abs().max().item(), 1e-3)

    def test_cpp_self_play_double_buffered_and_jit_on_cpu(self) -> None:
        net = ChessNetwork(channels=16, blocks=1, use_se=True, use_bn=True, conv_policy=True, wdl_value=True)
        for use_jit in (False, True):
            games = cpp_self_play_pool(
                network=net,
                num_games=4,
                concurrent_games=4,
                num_workers=2,
                simulations=6,
                device=torch.device("cpu"),
                amp=False,
                playout_cap_prob=0.5,
                fast_simulations=3,
                forced_playouts_k=2.0,
                policy_pruning=True,
                random_opening_plies=2,
                random_opening_prob=0.5,
                max_plies=14,
                resign_threshold=-0.92,
                use_cpp_jit=use_jit,
                seed=99,
            )
            self.assertEqual(len(games), 4)
            self.assertTrue(any(len(g) > 0 for g in games))
            for g in games:
                for obs, l_idx, l_prob, val in g:
                    self.assertEqual(obs.shape, (INPUT_CHANNELS, 8, 8))
                    self.assertEqual(obs.dtype, torch.float16)
                    self.assertEqual(l_idx.dtype, torch.int16)
                    self.assertEqual(l_prob.dtype, torch.float16)
                    self.assertAlmostEqual(float(l_prob.float().sum().item()), 1.0, places=2)
                    self.assertIn(val, (-1.0, 0.0, 1.0))


class OptimizationTests(unittest.TestCase):
    def test_masked_softmax_matches_torch(self) -> None:
        torch.manual_seed(0)
        row = torch.randn(ACTION_SIZE)
        legal = [3, 42, 100, 999, 4671]
        got = _masked_softmax_row(row.tolist(), legal)
        expected = torch.softmax(row[torch.tensor(legal)], dim=0).tolist()
        max_diff = max(abs(a - b) for a, b in zip(got, expected))
        self.assertLess(max_diff, 1e-6)

    def test_fpu_reduction_changes_unvisited_selection(self) -> None:
        node = Node(ChessState.initial())
        legal = node.state.legal_actions()[:3]
        node.create_edges_compact(legal, [0.4, 0.35, 0.25])
        node._value_est = -0.8
        node._n = [1.0, 0.0, 0.0]
        node._q = [-0.6, 0.0, 0.0]
        node._total_n = 1.0

        mcts_fpu = MCTS(ChessNetwork(channels=16, blocks=1), simulations=2, fpu_reduction=0.25)
        idx_fpu, _ = mcts_fpu._select_idx(node)
        self.assertEqual(idx_fpu, 0)

    def test_network_v2_conv_policy_wdl_bn_and_ema(self) -> None:
        net = ChessNetwork(channels=16, blocks=2, use_se=True, use_bn=True, conv_policy=True, wdl_value=True)
        x = torch.randn(4, INPUT_CHANNELS, 8, 8)
        p_logits, val = net(x)
        self.assertEqual(p_logits.shape, (4, ACTION_SIZE))
        self.assertEqual(val.shape, (4,))
        self.assertTrue(torch.all(val >= -1.0) and torch.all(val <= 1.0))

        p_tr, wdl_logits = net.forward_train(x)
        self.assertEqual(p_tr.shape, (4, ACTION_SIZE))
        self.assertEqual(wdl_logits.shape, (4, 3))
        self.assertTrue(torch.allclose(p_logits, p_tr))

        ema = EMAWeights(net, decay=0.9)
        with torch.no_grad():
            for p in net.parameters():
                p.add_(1.0)
        ema.update(net)
        diff = sum((ep - sp).abs().sum().item() for ep, sp in zip(ema.net.parameters(), net.parameters()))
        self.assertGreater(diff, 0.0)

    def test_flat_replay_buffer_growth_surprise_and_wdl_train(self) -> None:
        buf = FlatReplayBuffer(max_capacity=10, initial_alloc=4)
        st = ChessState.initial()
        legal = torch.tensor(st.legal_actions(), dtype=torch.int16)
        probs = torch.softmax(torch.randn(len(legal)), dim=0).half()
        batch5 = [(st.encode_half(), legal, probs, 1.0, -0.5) for _ in range(12)]
        buf.extend_samples(batch5, surprise_weight=0.5)
        self.assertEqual(len(buf), 10)
        self.assertTrue(torch.allclose(buf.weights[:10], torch.full((10,), 1.25)))

        # Test save/load roundtrip
        buf2 = FlatReplayBuffer(max_capacity=10, initial_alloc=4)
        buf2.load_state_dict(buf.state_dict())
        self.assertEqual(len(buf2), 10)
        self.assertTrue(torch.equal(buf2.obs[:10], buf.obs[:10]))

        # Train step with WDL + conv_policy + BN + TrainForwardWrapper
        raw_net = ChessNetwork(channels=16, blocks=1, use_se=True, use_bn=True, conv_policy=True, wdl_value=True)
        train_mod = TrainForwardWrapper(raw_net)
        opt = torch.optim.AdamW(raw_net.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        tot, pol, val = train_on_replay(
            train_mod, opt, buf, torch.device("cpu"), batch_size=4, steps=2, amp=False, amp_dtype=torch.float32, scaler=scaler
        )
        self.assertGreater(tot, 0.0)
        self.assertGreater(pol, 0.0)
        self.assertGreater(val, 0.0)

    def test_sparse_policy_loss_matches_dense(self) -> None:
        torch.manual_seed(42)
        net_sparse = ChessNetwork(channels=16, blocks=1, use_se=True)
        net_dense = ChessNetwork(channels=16, blocks=1, use_se=True)
        net_dense.load_state_dict(net_sparse.state_dict())

        st = ChessState.initial()
        legal = torch.tensor(st.legal_actions(), dtype=torch.int16)
        probs = torch.softmax(torch.randn(len(legal)), dim=0).half()
        sample = (st.encode_half(), legal, probs, 0.5)
        batch = [sample, sample]

        states, rows, cols, p_vec, target_v = _build_batch_tensors(
            batch, torch.device("cpu"), amp=False, amp_dtype=torch.float32
        )
        logits_s, vals_s = net_sparse(states)
        loss_s = -(p_vec * F.log_softmax(logits_s.float(), dim=1)[rows, cols]).sum() / len(batch)
        loss_s = loss_s + F.mse_loss(vals_s.float(), target_v)

        dense_target = torch.zeros((len(batch), ACTION_SIZE), dtype=torch.float32)
        for i in range(len(batch)):
            dense_target[i, legal.long()] = probs.float()
        logits_d, vals_d = net_dense(states)
        loss_d = -(dense_target * F.log_softmax(logits_d.float(), dim=1)).sum(dim=1).mean()
        loss_d = loss_d + F.mse_loss(vals_d.float(), target_v)

        self.assertAlmostEqual(float(loss_s.item()), float(loss_d.item()), places=5)
        loss_s.backward()
        loss_d.backward()
        for ps, pd in zip(net_sparse.parameters(), net_dense.parameters()):
            self.assertTrue(torch.allclose(ps.grad, pd.grad, atol=1e-5))

    def test_cosine_lr_schedule(self) -> None:
        self.assertAlmostEqual(_compute_iteration_lr(3e-4, None, 10, 100), 3e-4)
        self.assertAlmostEqual(_compute_iteration_lr(3e-4, 5e-5, 1, 101), 3e-4)
        self.assertAlmostEqual(_compute_iteration_lr(3e-4, 5e-5, 101, 101), 5e-5)
        self.assertAlmostEqual(_compute_iteration_lr(3e-4, 1e-4, 51, 101), 2e-4)
        # Warmup ramp + post-warmup cosine decay
        self.assertAlmostEqual(_compute_iteration_lr(5e-5, 1e-5, 1, 105, warmup_iters=5), 1.8e-5)
        self.assertAlmostEqual(_compute_iteration_lr(5e-5, 1e-5, 5, 105, warmup_iters=5), 5e-5)
        self.assertAlmostEqual(_compute_iteration_lr(5e-5, 1e-5, 55, 105, warmup_iters=5), 3e-5)
        self.assertAlmostEqual(_compute_iteration_lr(5e-5, 1e-5, 105, 105, warmup_iters=5), 1e-5)

    def test_pretrain_mix_buffer_and_mixed_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "pre.pt"
            st = ChessState.initial()
            legal = torch.tensor(st.legal_actions(), dtype=torch.int16)
            probs = torch.full((len(legal),), 1.0 / len(legal), dtype=torch.float16)
            torch.save(
                {
                    "states": st.encode_half().unsqueeze(0).repeat(12, 1, 1, 1),
                    "actions": legal[:12].long(),
                    "values": torch.tensor([1.0, 0.0, -1.0] * 4, dtype=torch.float32),
                },
                cache_path,
            )
            mix_buf = PretrainMixBuffer(cache_path, max_samples=8, seed=7)
            self.assertEqual(len(mix_buf), 8)

            replay = FlatReplayBuffer(max_capacity=16, initial_alloc=8)
            replay.extend_samples([(st.encode_half(), legal, probs, 1.0, 0.0) for _ in range(10)])
            raw_net = ChessNetwork(channels=16, blocks=1, use_se=True, use_bn=True, conv_policy=True, wdl_value=True)
            train_mod = TrainForwardWrapper(raw_net)
            opt = torch.optim.AdamW(raw_net.parameters(), lr=1e-3)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            tot, pol, val = train_on_replay(
                train_mod,
                opt,
                replay,
                torch.device("cpu"),
                batch_size=8,
                steps=2,
                amp=False,
                amp_dtype=torch.float32,
                scaler=scaler,
                pretrain_mix_buf=mix_buf,
                pretrain_mix=0.25,
            )
            self.assertGreater(tot, 0.0)
            self.assertGreater(pol, 0.0)
            self.assertGreater(val, 0.0)

    def test_persistent_python_server_and_pool_cpu(self) -> None:
        raw_net = ChessNetwork(channels=16, blocks=1, use_se=True)
        with PersistentSelfPlayServer(
            num_workers=2,
            max_concurrent_games=4,
            device=torch.device("cpu"),
            amp=False,
            target_eval_batch=64,
            batch_coalesce_ms=0.5,
        ) as server:
            g1 = server.run_iteration(
                network=raw_net,
                num_games=1,
                concurrent_games=2,
                simulations=4,
                max_plies=8,
                playout_cap_prob=0.5,
                fast_simulations=2,
                base_seed=11,
            )
            self.assertEqual(len(g1), 1)
        g2 = self_play_pool(
            network=raw_net,
            num_games=2,
            concurrent_games=2,
            simulations=4,
            device="cpu",
            amp=False,
            playout_cap_prob=0.5,
            fast_simulations=2,
            max_plies=8,
        )
        self.assertEqual(len(g2), 2)

    def test_end_to_end_cpp_pgn_pretrain_cpp_jit_rl_eval_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pgn_path = tmp / "sample.pgn.zip"
            pgn_text = (
                '[Event "Test"]\n'
                '[WhiteElo "2100"]\n'
                '[BlackElo "2150"]\n'
                '[Result "1-0"]\n\n'
                "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0\n\n"
                '[Event "Test2"]\n'
                '[WhiteElo "2050"]\n'
                '[BlackElo "2080"]\n'
                '[Result "0-1"]\n\n'
                "1. f3 e5 2. g4 Qh4# 0-1\n\n"
            )
            with zipfile.ZipFile(pgn_path, "w") as zf:
                zf.writestr("sample.pgn", pgn_text * 5)
            cache_path = tmp / "pretrain_cache.pt"
            pretrain_ckpt = tmp / "pretrained.pt"
            rl_ckpt = tmp / "rl.pt"
            replay_path = tmp / "rl.replay.pt"
            log_file = tmp / "live.log"

            pretrain_cmd = [
                sys.executable,
                "-m",
                "Chess.pretrain",
                "--pgn",
                str(pgn_path),
                "--cpp-pgn",
                "--parse-workers",
                "2",
                "--min-elo",
                "2000",
                "--skip-opening-plies",
                "0",
                "--val-split",
                "0.2",
                "--channels",
                "16",
                "--blocks",
                "1",
                "--se",
                "--bn",
                "--conv-policy",
                "--wdl",
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--cache-path",
                str(cache_path),
                "--checkpoint",
                str(pretrain_ckpt),
                "--log-file",
                str(log_file),
                "--device",
                "cpu",
            ]
            subprocess.run(pretrain_cmd, check=True)
            self.assertTrue(cache_path.exists())
            self.assertTrue(pretrain_ckpt.exists())

            train_cmd = [
                sys.executable,
                "-m",
                "Chess.train",
                "--resume",
                str(pretrain_ckpt),
                "--cpp-mcts",
                "--cpp-jit",
                "--iterations",
                "2",
                "--games-per-iteration",
                "4",
                "--self-play-batch",
                "4",
                "--workers",
                "2",
                "--simulations",
                "6",
                "--playout-cap-prob",
                "0.5",
                "--fast-simulations",
                "2",
                "--forced-playouts",
                "2.0",
                "--policy-pruning",
                "--random-opening-plies",
                "2",
                "--random-opening-prob",
                "0.5",
                "--max-plies",
                "12",
                "--batch-size",
                "4",
                "--training-steps",
                "2",
                "--max-epochs-per-iter",
                "0.5",
                "--pretrain-cache",
                str(cache_path),
                "--pretrain-mix",
                "0.25",
                "--warmup-iters",
                "1",
                "--reset-optimizer",
                "--surprise-weight",
                "0.5",
                "--lr-min",
                "1e-5",
                "--ema-decay",
                "0.99",
                "--save-replay-every",
                "1",
                "--eval-every",
                "2",
                "--eval-games",
                "2",
                "--eval-simulations",
                "4",
                "--checkpoint",
                str(rl_ckpt),
                "--replay-path",
                str(replay_path),
                "--log-file",
                str(log_file),
                "--device",
                "cpu",
            ]
            subprocess.run(train_cmd, check=True)
            self.assertTrue(rl_ckpt.exists())
            self.assertTrue(replay_path.exists())
            log_text = log_file.read_text(encoding="utf-8")
            self.assertIn("saved pretrained checkpoint", log_text)
            self.assertIn("eval iter=2 vs_greedy=", log_text)

            for opp, extra in [
                ("random", []),
                ("greedy", []),
                ("checkpoint", ["--opponent-checkpoint", str(pretrain_ckpt)]),
            ]:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "Chess.evaluate",
                        "--checkpoint",
                        str(rl_ckpt),
                        "--use-ema",
                        "--opponent",
                        opp,
                        "--games",
                        "2",
                        "--simulations",
                        "4",
                        "--max-plies",
                        "10",
                        "--device",
                        "cpu",
                        *extra,
                    ],
                    check=True,
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for H100-mirror GPU tests")
    def test_cuda_h100_mirror_compile_jit_graphs_and_resume(self) -> None:
        device = torch.device("cuda")
        raw_net = ChessNetwork(
            channels=32, blocks=2, use_se=True, use_bn=True, conv_policy=True, wdl_value=True
        ).to(device)
        graph_net = BucketedCUDAGraphNetwork(
            raw_net, device=device, amp=True, amp_dtype=torch.bfloat16, channels_last=True, buckets=(8, 16, 32)
        )
        x = torch.randn((5, INPUT_CHANNELS, 8, 8), device=device, dtype=torch.bfloat16)
        l1, v1 = graph_net(x)
        self.assertEqual(l1.shape, (5, ACTION_SIZE))
        self.assertEqual(v1.shape, (5,))

        # Verify TrainForwardWrapper + torch.compile + FlatReplayBuffer + CUDA copy-stream prefetch
        train_mod = prepare_network(
            TrainForwardWrapper(raw_net), device, channels_last=True, compile_model=True
        )
        self.assertIs(unwrap_network(train_mod), raw_net)

        buf = FlatReplayBuffer(max_capacity=16, initial_alloc=8)
        st = ChessState.initial()
        legal = torch.tensor(st.legal_actions(), dtype=torch.int16)
        probs = torch.full((len(legal),), 1.0 / len(legal), dtype=torch.float16)
        buf.extend_samples([(st.encode_half(), legal, probs, 1.0, 0.0) for _ in range(12)], surprise_weight=0.5)
        opt = torch.optim.AdamW(raw_net.parameters(), lr=1e-2)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        tot, pol, val = train_on_replay(
            train_mod, opt, buf, device, batch_size=6, steps=3, amp=True, amp_dtype=torch.bfloat16, scaler=scaler, channels_last=True
        )
        self.assertGreater(tot, 0.0)
        self.assertGreater(pol, 0.0)
        self.assertGreater(val, 0.0)

        # Confirm CUDA graph automatically observes updated in-place weights
        l2, _ = graph_net(x)
        self.assertGreater((l2 - l1).abs().max().item(), 1e-4)

        # End-to-end CLI on CUDA matching train_h100.pbs flags (with --compile, --cpp-jit, --resume)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pgn_path = tmp / "sample.pgn.zip"
            pgn_text = (
                '[Event "Test"]\n[WhiteElo "2100"]\n[BlackElo "2150"]\n[Result "1-0"]\n\n'
                "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0\n\n"
                '[Event "Test2"]\n[WhiteElo "2050"]\n[BlackElo "2080"]\n[Result "0-1"]\n\n'
                "1. f3 e5 2. g4 Qh4# 0-1\n\n"
            )
            with zipfile.ZipFile(pgn_path, "w") as zf:
                zf.writestr("sample.pgn", pgn_text * 5)
            pre_cache = tmp / "pre_cache.pt"
            pre_ckpt = tmp / "pre.pt"
            rl_ckpt = tmp / "rl.pt"
            replay_path = tmp / "rl.replay.pt"
            log_file = tmp / "h100_mirror.log"

            subprocess.run(
                [
                    sys.executable, "-m", "Chess.pretrain",
                    "--pgn", str(pgn_path), "--cpp-pgn", "--parse-workers", "2",
                    "--min-elo", "2000", "--skip-opening-plies", "0", "--val-split", "0.2",
                    "--channels", "32", "--blocks", "2", "--se", "--bn", "--conv-policy", "--wdl",
                    "--epochs", "1", "--batch-size", "8", "--num-workers", "0",
                    "--cache-path", str(pre_cache),
                    "--checkpoint", str(pre_ckpt), "--log-file", str(log_file),
                    "--device", "cuda", "--bf16", "--channels-last", "--compile",
                ],
                check=True,
            )

            common_rl = [
                sys.executable, "-m", "Chess.train",
                "--cpp-mcts", "--cpp-jit",
                "--iterations", "2", "--games-per-iteration", "4", "--self-play-batch", "4", "--workers", "2",
                "--simulations", "8", "--playout-cap-prob", "0.5", "--fast-simulations", "3",
                "--forced-playouts", "0.0",
                "--random-opening-plies", "2", "--random-opening-prob", "0.1",
                "--max-plies", "12", "--batch-size", "4", "--training-steps", "2", "--max-epochs-per-iter", "0.5",
                "--pretrain-cache", str(pre_cache), "--pretrain-mix", "0.25", "--pretrain-max-samples", "32",
                "--learning-rate", "5e-5", "--lr-min", "1e-5", "--warmup-iters", "1",
                "--ema-decay", "0.995", "--save-replay-every", "1",
                "--eval-every", "2", "--eval-games", "2", "--eval-simulations", "4",
                "--checkpoint", str(rl_ckpt), "--replay-path", str(replay_path), "--log-file", str(log_file),
                "--device", "cuda", "--bf16", "--channels-last", "--compile",
            ]
            # Initial run from pretrained checkpoint
            subprocess.run([*common_rl, "--resume", str(pre_ckpt), "--reset-optimizer"], check=True)
            # Second run resuming RL checkpoint + FlatReplayBuffer
            subprocess.run([*common_rl, "--resume", str(rl_ckpt)], check=True)
            log_text = log_file.read_text(encoding="utf-8")
            self.assertIn("resetting optimizer state", log_text)
            self.assertIn("loaded_pretrain_mix=", log_text)
            self.assertIn("eval iter=2 vs_greedy=", log_text)
            self.assertIn("eval iter=4 vs_greedy=", log_text)


if __name__ == "__main__":
    unittest.main()

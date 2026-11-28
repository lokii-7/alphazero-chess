# `tests/` — Chess & C++ Engine Test Suite

> **TL;DR**
> Automated unit and end-to-end tests covering Chess rules, `8x8x73` move encoding, C++17 `perft` / PGN parsing / LibTorch JIT self-play, replay buffer optimizations, and CUDA H100-mirror pipelines.
>
> ```bash
> # Run the full test suite from the repository root
> python3 -m unittest discover -s tests -v
> ```

---

## What's in This Directory

| File | Description |
| :--- | :--- |
| `test_chess.py` | `unittest` suite containing `ChessCoreTests`, `CppEngineTests`, and `OptimizationTests` |
| `test_eval.py` | `unittest` suite for `eval/` UI helpers, CLI defaults, and piece sprite rendering |

---

## How to Run the Tests

Run all tests from the **repository root**:

```bash
python3 -m unittest discover -s tests -v
```

Run a single test class or individual test:

```bash
# Core Python Chess rules & move encoding
python3 -m unittest tests.test_chess.ChessCoreTests -v

# C++ bitboard perft, PGN parser, and LibTorch JIT self-play
python3 -m unittest tests.test_chess.CppEngineTests -v

# Loss equivalence, FlatReplayBuffer, LR schedules, and end-to-end CLI tests
python3 -m unittest tests.test_chess.OptimizationTests -v
```

---

## Technical Details

### Test Breakdown (`test_chess.py`)

1. **`ChessCoreTests`**
   - `test_move_encoder_roundtrip_special_moves`: verifies bijection between `python-chess` legal moves and `MoveEncoder` across castling, en passant, and all underpromotions for both colors.
   - `test_terminal_states_and_draw_rules`: checks checkmate, stalemate, insufficient material, 50-move rule, and threefold repetition.
   - `test_encode_matches_board_pieces_and_meta`: verifies `119x8x8` float32/float16 encoding and material metadata planes.
   - `test_existing_checkpoint_compatibility`: loads `checkpoints/chess_rtx4050.pt` if present (skipped otherwise) and runs a 4-sim MCTS search.

2. **`CppEngineTests`**
   - `test_cpp_pin_aware_perft_exact_counts`: runs exact `perft` up to depth 4 against standard Kiwipete and promotion test FENs.
   - `test_cpp_play_actions_history_repetition_and_encoding`: verifies C++ action playback, repetition draws, legal moves, and `119x8x8` tensor parity against Python `ChessState`.
   - `test_cpp_pgn_parser_matches_python_chess`: compares multi-threaded C++ SAN PGN parsing (with comments and variations) against `chess.pgn`.
   - `test_cpp_self_play_double_buffered_and_jit_on_cpu`: exercises `cpp_self_play_pool` with both Python callbacks (`use_cpp_jit=False`) and TorchScript (`use_cpp_jit=True`).

3. **`OptimizationTests`**
   - Verifies `_masked_softmax_row`, FPU reduction, SE + BatchNorm + `conv_policy` + `wdl` + `EMAWeights`, `FlatReplayBuffer` growth/surprise weighting/serialization, sparse vs. dense policy cross-entropy equivalence, warmup + cosine LR math, `PretrainMixBuffer`, `PersistentSelfPlayServer`, and a full CPU `pretrain -> train --cpp-mcts --cpp-jit -> evaluate` CLI pipeline.
   - `test_cuda_h100_mirror_compile_jit_graphs_and_resume` (runs when CUDA is available; skipped on CPU-only hosts): tests `BucketedCUDAGraphNetwork`, `torch.compile`, `bfloat16` + `channels_last`, and an end-to-end CUDA CLI run matching `train_h100.pbs` flags.

> **First-run note:** `CppEngineTests` and `OptimizationTests` JIT-compile `Chess/cpp_engine.cpp` via `torch.utils.cpp_extension.load` (requires a C++17 compiler such as `g++`). Subsequent runs reuse the cached extension.

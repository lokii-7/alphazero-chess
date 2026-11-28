"""Tests for the Chess.com-style eval GUI helpers, sprite generator, and CLI parser."""

from __future__ import annotations

import os
import unittest

try:
    import chess
    HAS_CHESS = True
except ImportError:
    HAS_CHESS = False

try:
    import pygame
    HAS_PYGAME = True
except ImportError:
    HAS_PYGAME = False


@unittest.skipUnless(HAS_CHESS, "python-chess required for eval UI helper tests")
class EvalHelpersTests(unittest.TestCase):
    def test_captured_and_material_accounting(self) -> None:
        from eval.ui import compute_captured_and_material

        board = chess.Board()
        cap_w, cap_b, diff = compute_captured_and_material(board)
        self.assertEqual(cap_w, [])
        self.assertEqual(cap_b, [])
        self.assertEqual(diff, 0)

        board.remove_piece_at(chess.D8)
        board.remove_piece_at(chess.B1)
        cap_w, cap_b, diff = compute_captured_and_material(board)
        self.assertEqual(cap_w, ["q"])
        self.assertEqual(cap_b, ["n"])
        self.assertEqual(diff, 6)

    def test_eval_formatting_and_terminal_description(self) -> None:
        from eval.ui import describe_terminal_state, format_eval_score

        lbl, frac = format_eval_score(0.0)
        self.assertEqual(lbl, "0.00")
        self.assertAlmostEqual(frac, 0.5)

        mate_board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        lbl_m, frac_m = format_eval_score(0.0, mate_board)
        self.assertEqual(lbl_m, "#")
        self.assertEqual(frac_m, 0.0)
        self.assertEqual(describe_terminal_state(mate_board), ("Black Won", "by Checkmate"))

    def test_cli_parser_defaults(self) -> None:
        from pathlib import Path
        from eval.play import build_parser, resolve_default_checkpoint

        args = build_parser().parse_args([])
        self.assertIsNone(args.checkpoint)
        self.assertEqual(args.color, "white")
        self.assertEqual(args.simulations, 128)
        self.assertEqual(resolve_default_checkpoint(Path("custom.pt")), Path("custom.pt"))

    def test_stockfish_gauntlet_level_specs(self) -> None:
        from eval.stockfish_gauntlet import build_level_spec, parse_elo_grid

        self.assertEqual(parse_elo_grid(700, 1500, 100), [700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500])
        spec_1500 = build_level_spec(1500, uci_elo_min=1320, uci_elo_max=3190, has_skill_level=True)
        self.assertEqual(spec_1500.mode, "native_uci_elo")
        self.assertEqual(spec_1500.uci_elo, 1500)

        spec_700 = build_level_spec(700, uci_elo_min=1320, uci_elo_max=3190, has_skill_level=True)
        self.assertEqual(spec_700.mode, "subfloor_calibrated")
        self.assertIsNone(spec_700.uci_elo)
        self.assertEqual(spec_700.skill_level, 0)
        self.assertGreater(spec_700.random_move_prob, 0.0)


@unittest.skipUnless(HAS_PYGAME, "pygame required for sprite generation test")
class EvalSpritesTests(unittest.TestCase):
    def test_build_piece_sprites_all_twelve_pieces(self) -> None:
        from eval.pieces import build_piece_sprites

        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        try:
            sprites = build_piece_sprites(64)
            self.assertEqual(len(sprites), 12)
            for is_white in (True, False):
                for sym in ("p", "n", "b", "r", "q", "k"):
                    surf = sprites[(is_white, sym)]
                    self.assertEqual(surf.get_size(), (64, 64))
        finally:
            pygame.quit()


if __name__ == "__main__":
    unittest.main()

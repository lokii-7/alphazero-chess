"""Chess.com-inspired interactive Pygame UI for playing against AlphaZero MCTS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chess
import torch

from Chess.engine import ChessNetwork, ChessState, MCTS, MoveEncoder, Node
from Chess.evaluate import load_network

from .pieces import build_piece_sprites

# Chess.com Dark Theme + Classic Green Board Palette
BG_DARK = (48, 46, 43)           # #302E2B
PANEL_BG = (38, 36, 33)          # #262421
CARD_BG = (33, 31, 29)           # #211F1D
ROW_ALT_BG = (43, 41, 38)        # #2B2926
BORDER_COL = (60, 58, 55)        # #3C3A37
TEXT_PRIMARY = (238, 238, 236)   # #EEEEEС
TEXT_MUTED = (165, 163, 158)     # #A5A39E
ACCENT_GREEN = (129, 182, 76)    # #81B64C
ACCENT_GREEN_HOVER = (149, 200, 94)
BUTTON_BG = (60, 58, 55)         # #3C3A37
BUTTON_HOVER = (78, 75, 71)

LIGHT_SQ = (238, 238, 210)       # #EEEED2
DARK_SQ = (118, 150, 86)         # #769656
LAST_LIGHT_SQ = (246, 246, 105)  # #F6F669
LAST_DARK_SQ = (186, 202, 68)    # #BACA44
CHECK_COL = (224, 70, 70)

SIM_PRESETS = (16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024)

_START_COUNTS = {
    chess.PAWN: 8,
    chess.KNIGHT: 2,
    chess.BISHOP: 2,
    chess.ROOK: 2,
    chess.QUEEN: 1,
}
_PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}
_CAPTURE_ORDER = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN)
_SYMBOL_MAP = {
    chess.PAWN: "p",
    chess.KNIGHT: "n",
    chess.BISHOP: "b",
    chess.ROOK: "r",
    chess.QUEEN: "q",
}


@dataclass
class HistoryEntry:
    state_before: ChessState
    move: chess.Move
    san: str
    white_eval: float
    mcts_summary: Optional[Dict[str, Any]] = None


def compute_captured_and_material(board: chess.Board) -> Tuple[List[str], List[str], int]:
    """Return ``(captured_by_white, captured_by_black, white_material_diff)``."""
    captured_by_white: List[str] = []
    captured_by_black: List[str] = []
    white_mat = 0
    black_mat = 0
    for pt in _CAPTURE_ORDER:
        w_cnt = len(board.pieces(pt, chess.WHITE))
        b_cnt = len(board.pieces(pt, chess.BLACK))
        white_mat += w_cnt * _PIECE_VALUES[pt]
        black_mat += b_cnt * _PIECE_VALUES[pt]
        sym = _SYMBOL_MAP[pt]
        captured_by_white.extend([sym] * max(0, _START_COUNTS[pt] - b_cnt))
        captured_by_black.extend([sym] * max(0, _START_COUNTS[pt] - w_cnt))
    return captured_by_white, captured_by_black, white_mat - black_mat


def format_eval_score(white_val: float, board: Optional[chess.Board] = None) -> Tuple[str, float]:
    """Return ``(label, white_bar_fraction)`` for the left evaluation bar."""
    if board is not None and board.is_checkmate():
        white_won = board.turn == chess.BLACK
        return ("#", 1.0 if white_won else 0.0)
    clamped = max(-1.0, min(1.0, float(white_val)))
    frac = max(0.04, min(0.96, 0.5 + 0.5 * clamped))
    if abs(clamped) < 0.005:
        return ("0.00", frac)
    return (f"{clamped:+.2f}", frac)


def describe_terminal_state(board: chess.Board) -> Tuple[str, str]:
    """Return ``(headline, reason)`` for a finished chess game."""
    if board.is_checkmate():
        winner = "White" if board.turn == chess.BLACK else "Black"
        return (f"{winner} Won", "by Checkmate")
    if board.is_stalemate():
        return ("Draw", "by Stalemate")
    if board.is_insufficient_material():
        return ("Draw", "by Insufficient Material")
    if board.halfmove_clock >= 100 or board.is_fifty_moves():
        return ("Draw", "by 50-Move Rule")
    if board.is_repetition(3):
        return ("Draw", "by Threefold Repetition")
    return ("Draw", "Game Over")


def extract_mcts_summary(
    root: Node, board: chess.Board, side_to_move: chess.Color, top_k: int = 3
) -> Dict[str, Any]:
    """Summarize root visits, top candidate SAN moves, and White-perspective value."""
    legal = root._legal
    counts = root._n or []
    q_vals = root._q or []
    total_n = max(1.0, float(root._total_n))
    sign = 1.0 if side_to_move == chess.WHITE else -1.0

    candidates: List[Tuple[str, int, float, float]] = []
    if legal and counts:
        ranked = sorted(range(len(legal)), key=lambda i: counts[i], reverse=True)
        for idx in ranked[:top_k]:
            move = MoveEncoder.decode(legal[idx], board)
            san = board.san(move)
            n_i = int(round(counts[idx]))
            pct = float(counts[idx]) / total_n
            q_white = sign * (float(q_vals[idx]) if idx < len(q_vals) and counts[idx] > 0 else float(root._value_est))
            candidates.append((san, n_i, pct, q_white))
        best_q = q_vals[ranked[0]] if counts[ranked[0]] > 0 else root._value_est
        white_eval = sign * float(best_q)
    else:
        white_eval = sign * float(root._value_est)

    return {
        "white_eval": max(-1.0, min(1.0, white_eval)),
        "total_visits": int(round(root._total_n)),
        "top_moves": candidates,
    }


def _select_action_from_root(root: Node, temperature: float, rng: random.Random) -> Tuple[int, float]:
    legal, probs = root.visit_probs_compact(temperature)
    if not legal:
        raise RuntimeError("MCTS returned no legal moves")
    if temperature <= 1e-3:
        best_idx = max(range(len(probs)), key=probs.__getitem__)
    else:
        best_idx = rng.choices(range(len(legal)), weights=probs, k=1)[0]
    q_val = root._q[best_idx] if (root._q and root._n and root._n[best_idx] > 0) else root._value_est
    return legal[best_idx], float(q_val)


def _sys_font(pygame, size: int, bold: bool = False):
    for name in ("Inter", "Segoe UI", "DejaVu Sans", "Liberation Sans", "Arial"):
        matched = pygame.font.match_font(name, bold=bold)
        if matched:
            return pygame.font.Font(matched, size)
    return pygame.font.SysFont(None, size, bold=bold)


class ChessComUI:
    """Chess.com-styled interactive board and MCTS evaluation window."""

    def __init__(
        self,
        checkpoint_path: Path,
        network: ChessNetwork,
        config: dict,
        device: torch.device,
        human_color: chess.Color = chess.WHITE,
        simulations: int = 128,
        temperature: float = 0.0,
        fpu_reduction: float = 0.25,
        amp: bool = True,
        amp_dtype: torch.dtype = torch.float16,
        channels_last: bool = False,
        board_size_px: int = 640,
        seed: int = 7,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.network = network
        self.config = config
        self.device = device
        self.human_color = human_color
        self.flipped = human_color == chess.BLACK
        self.simulations = max(1, int(simulations))
        self.temperature = max(0.0, float(temperature))
        self.fpu_reduction = max(0.0, float(fpu_reduction))
        self.amp = amp
        self.amp_dtype = amp_dtype
        self.channels_last = channels_last
        self.rng = random.Random(seed)

        self.sq = max(48, board_size_px // 8)
        self.board_px = self.sq * 8
        self.pad = 18
        self.eval_w = 34
        self.eval_gap = 12
        self.player_h = 54
        self.player_gap = 10
        self.sidebar_gap = 18
        self.sidebar_w = 340

        self.board_x = self.pad + self.eval_w + self.eval_gap
        self.board_y = self.pad + self.player_h + self.player_gap
        self.sidebar_x = self.board_x + self.board_px + self.sidebar_gap
        self.win_w = self.sidebar_x + self.sidebar_w + self.pad
        self.win_h = self.board_y + self.board_px + self.player_gap + self.player_h + self.pad

        self.state = ChessState.initial()
        self.history: List[HistoryEntry] = []
        self.selected_sq: Optional[chess.Square] = None
        self.dragging_sq: Optional[chess.Square] = None
        self.drag_origin: Tuple[int, int] = (0, 0)
        self.drag_pos: Tuple[int, int] = (0, 0)
        self.drag_moved = False
        self.promotion_choices: Optional[List[chess.Move]] = None
        self.promotion_target_sq: Optional[chess.Square] = None
        self.move_scroll = 0
        self.dismiss_modal = False

        self.current_white_eval = 0.0
        self.displayed_bar_frac = 0.5
        self.last_mcts_summary: Optional[Dict[str, Any]] = None
        self.last_search_sec = 0.0
        self._lock = threading.Lock()
        self._search_gen = 0
        self._ai_thinking = False
        self._pending_ai_result: Optional[Tuple[int, int, float, Dict[str, Any], float]] = None
        self._pending_error: Optional[str] = None
        self._clickable_rects: Dict[str, Any] = {}
        self._promo_rects: List[Tuple[Any, chess.Move]] = []

    def _square_to_xy(self, square: chess.Square) -> Tuple[int, int]:
        file_idx = chess.square_file(square)
        rank_idx = chess.square_rank(square)
        col = (7 - file_idx) if self.flipped else file_idx
        row = rank_idx if self.flipped else (7 - rank_idx)
        return self.board_x + col * self.sq, self.board_y + row * self.sq

    def _xy_to_square(self, pos: Tuple[int, int]) -> Optional[chess.Square]:
        x, y = pos
        if not (self.board_x <= x < self.board_x + self.board_px and self.board_y <= y < self.board_y + self.board_px):
            return None
        col = (x - self.board_x) // self.sq
        row = (y - self.board_y) // self.sq
        file_idx = (7 - col) if self.flipped else col
        rank_idx = row if self.flipped else (7 - row)
        return chess.square(file_idx, rank_idx)

    def _start_ai_search_if_needed(self) -> None:
        if self.state.terminal or self.state.current_player == self.human_color:
            return
        with self._lock:
            if self._ai_thinking:
                return
            self._search_gen += 1
            gen = self._search_gen
            self._ai_thinking = True
            self._pending_ai_result = None
            state_snapshot = self.state
            sims = self.simulations

        def worker() -> None:
            t0 = time.perf_counter()
            try:
                searcher = MCTS(
                    self.network,
                    simulations=sims,
                    device=self.device,
                    fpu_reduction=self.fpu_reduction,
                    amp=self.amp,
                    amp_dtype=self.amp_dtype,
                    channels_last=self.channels_last,
                )
                root = searcher.search(state_snapshot, add_root_noise=False)
                action, _ = _select_action_from_root(root, self.temperature, self.rng)
                summary = extract_mcts_summary(root, state_snapshot.board, state_snapshot.current_player)
                white_eval = summary["white_eval"]
                elapsed = time.perf_counter() - t0
                with self._lock:
                    if gen == self._search_gen:
                        self._pending_ai_result = (gen, action, white_eval, summary, elapsed)
                        self._ai_thinking = False
            except Exception as exc:  # pragma: no cover
                with self._lock:
                    if gen == self._search_gen:
                        self._pending_error = str(exc)
                        self._ai_thinking = False

        threading.Thread(target=worker, daemon=True).start()

    def _consume_ai_result(self) -> None:
        with self._lock:
            res = self._pending_ai_result
            if res is None:
                return
            gen, action, white_eval, summary, elapsed = res
            if gen != self._search_gen:
                self._pending_ai_result = None
                return
            self._pending_ai_result = None

        move = MoveEncoder.decode(action, self.state.board)
        san = self.state.board.san(move)
        self.history.append(HistoryEntry(self.state, move, san, white_eval, summary))
        self.state = self.state.apply(action)
        self.current_white_eval = white_eval
        self.last_mcts_summary = summary
        self.last_search_sec = elapsed
        self.selected_sq = None
        self.dragging_sq = None
        self.dismiss_modal = False
        self._scroll_moves_to_bottom()

    def _commit_human_move(self, move: chess.Move) -> None:
        san = self.state.board.san(move)
        self.history.append(HistoryEntry(self.state, move, san, self.current_white_eval, None))
        self.state = self.state.apply_move(move)
        self.selected_sq = None
        self.dragging_sq = None
        self.promotion_choices = None
        self.promotion_target_sq = None
        self.dismiss_modal = False
        self._scroll_moves_to_bottom()
        self._start_ai_search_if_needed()

    def _scroll_moves_to_bottom(self) -> None:
        total_rows = (len(self.history) + 1) // 2
        self.move_scroll = max(0, total_rows - 10)

    def _new_game(self, swap_color: bool = False) -> None:
        with self._lock:
            self._search_gen += 1
            self._ai_thinking = False
            self._pending_ai_result = None
            self._pending_error = None
        if swap_color:
            self.human_color = not self.human_color
            self.flipped = self.human_color == chess.BLACK
        self.state = ChessState.initial()
        self.history.clear()
        self.selected_sq = None
        self.dragging_sq = None
        self.promotion_choices = None
        self.promotion_target_sq = None
        self.current_white_eval = 0.0
        self.last_mcts_summary = None
        self.last_search_sec = 0.0
        self.move_scroll = 0
        self.dismiss_modal = False
        self._start_ai_search_if_needed()

    def _undo_move(self) -> None:
        if not self.history:
            return
        with self._lock:
            self._search_gen += 1
            self._ai_thinking = False
            self._pending_ai_result = None
        self.promotion_choices = None
        self.selected_sq = None
        self.dragging_sq = None
        self.dismiss_modal = False

        entry = self.history.pop()
        self.state = entry.state_before
        while self.history and self.state.current_player != self.human_color:
            entry = self.history.pop()
            self.state = entry.state_before

        if self.history:
            self.current_white_eval = self.history[-1].white_eval
            self.last_mcts_summary = next(
                (h.mcts_summary for h in reversed(self.history) if h.mcts_summary is not None), None
            )
        else:
            self.current_white_eval = 0.0
            self.last_mcts_summary = None
        self._scroll_moves_to_bottom()

    def _adjust_sims(self, delta: int) -> None:
        idx = min(range(len(SIM_PRESETS)), key=lambda i: abs(SIM_PRESETS[i] - self.simulations))
        new_idx = max(0, min(len(SIM_PRESETS) - 1, idx + delta))
        self.simulations = SIM_PRESETS[new_idx]

    def _handle_board_press(self, pos: Tuple[int, int]) -> None:
        if self.promotion_choices is not None:
            for rect, move in self._promo_rects:
                if rect.collidepoint(pos):
                    self._commit_human_move(move)
                    return
            self.promotion_choices = None
            self.promotion_target_sq = None
            return

        if self.state.terminal or self.state.current_player != self.human_color:
            return

        sq = self._xy_to_square(pos)
        if sq is None:
            self.selected_sq = None
            return

        if self.selected_sq is not None and sq != self.selected_sq:
            candidates = [
                m for m in self.state.board.legal_moves
                if m.from_square == self.selected_sq and m.to_square == sq
            ]
            if candidates:
                if len(candidates) == 1:
                    self._commit_human_move(candidates[0])
                else:
                    self.promotion_choices = sorted(
                        candidates, key=lambda m: (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT).index(m.promotion or chess.QUEEN)
                    )
                    self.promotion_target_sq = sq
                return

        piece = self.state.board.piece_at(sq)
        if piece is not None and piece.color == self.human_color:
            self.selected_sq = sq
            self.dragging_sq = sq
            self.drag_origin = pos
            self.drag_pos = pos
            self.drag_moved = False
        else:
            self.selected_sq = None

    def _handle_board_release(self, pos: Tuple[int, int]) -> None:
        if self.dragging_sq is None:
            return
        from_sq = self.dragging_sq
        was_drag = self.drag_moved
        self.dragging_sq = None
        self.drag_moved = False
        if not was_drag or self.state.terminal or self.state.current_player != self.human_color:
            return
        target_sq = self._xy_to_square(pos)
        if target_sq is None or target_sq == from_sq:
            return
        candidates = [
            m for m in self.state.board.legal_moves
            if m.from_square == from_sq and m.to_square == target_sq
        ]
        if candidates:
            if len(candidates) == 1:
                self._commit_human_move(candidates[0])
            else:
                self.promotion_choices = sorted(
                    candidates, key=lambda m: (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT).index(m.promotion or chess.QUEEN)
                )
                self.promotion_target_sq = target_sq
        else:
            self.selected_sq = None

    def _draw_eval_bar(self, screen, pygame, font_small) -> None:
        bar_rect = pygame.Rect(self.pad, self.board_y, self.eval_w, self.board_px)
        label, target_frac = format_eval_score(self.current_white_eval, self.state.board)
        self.displayed_bar_frac += (target_frac - self.displayed_bar_frac) * 0.18

        pygame.draw.rect(screen, (36, 34, 31), bar_rect, border_radius=5)
        white_h = int(round(self.board_px * self.displayed_bar_frac))
        black_h = self.board_px - white_h

        if not self.flipped:
            if black_h > 0:
                pygame.draw.rect(screen, (62, 60, 56), (bar_rect.x, bar_rect.y, self.eval_w, black_h), border_radius=4)
            if white_h > 0:
                pygame.draw.rect(screen, (240, 240, 236), (bar_rect.x, bar_rect.y + black_h, self.eval_w, white_h), border_radius=4)
        else:
            if white_h > 0:
                pygame.draw.rect(screen, (240, 240, 236), (bar_rect.x, bar_rect.y, self.eval_w, white_h), border_radius=4)
            if black_h > 0:
                pygame.draw.rect(screen, (62, 60, 56), (bar_rect.x, bar_rect.y + white_h, self.eval_w, black_h), border_radius=4)

        pygame.draw.rect(screen, BORDER_COL, bar_rect, 1, border_radius=5)

        white_dominant = self.displayed_bar_frac >= 0.5
        text_on_bottom = (white_dominant and not self.flipped) or ((not white_dominant) and self.flipped)
        txt_color = (28, 27, 25) if white_dominant else (238, 238, 236)
        lbl_surf = font_small.render(label, True, txt_color)
        y_pos = bar_rect.bottom - 13 if text_on_bottom else bar_rect.top + 13
        screen.blit(lbl_surf, lbl_surf.get_rect(center=(bar_rect.centerx, y_pos)))

    def _draw_player_bar(
        self,
        screen,
        pygame,
        y: int,
        color: chess.Color,
        captured: Sequence[str],
        mat_adv: int,
        mini_sprites: Dict[Tuple[bool, str], object],
        font_name,
        font_meta,
    ) -> None:
        is_human = color == self.human_color
        is_turn = (not self.state.terminal) and (self.state.current_player == color)
        bar = pygame.Rect(self.board_x, y, self.board_px, self.player_h)
        pygame.draw.rect(screen, PANEL_BG, bar, border_radius=6)
        border = ACCENT_GREEN if is_turn else BORDER_COL
        pygame.draw.rect(screen, border, bar, 2 if is_turn else 1, border_radius=6)

        av = pygame.Rect(bar.x + 8, bar.y + 8, 38, 38)
        av_bg = (118, 150, 86) if not is_human else (78, 120, 165)
        pygame.draw.rect(screen, av_bg, av, border_radius=6)
        tag = "AZ" if not is_human else "YOU"
        tag_surf = font_meta.render(tag, True, (250, 250, 250))
        screen.blit(tag_surf, tag_surf.get_rect(center=av.center))

        title = "You" if is_human else "AlphaZero MCTS"
        name_surf = font_name.render(title, True, TEXT_PRIMARY)
        screen.blit(name_surf, (av.right + 12, bar.y + 7))

        if not is_human:
            badge_text = f"{self.simulations} sims"
            if self._ai_thinking and is_turn:
                dots = "." * (int(time.time() * 3) % 4)
                badge_text = f"Thinking{dots} ({self.simulations} sims)"
            elif self.last_search_sec > 0:
                badge_text = f"{self.simulations} sims · {self.last_search_sec:.2f}s"
            sub_col = ACCENT_GREEN if (self._ai_thinking and is_turn) else TEXT_MUTED
        else:
            badge_text = "Your turn" if is_turn else ("White" if color == chess.WHITE else "Black")
            sub_col = ACCENT_GREEN if is_turn else TEXT_MUTED
        sub_surf = font_meta.render(badge_text, True, sub_col)
        screen.blit(sub_surf, (av.right + 12, bar.y + 29))

        if captured or mat_adv > 0:
            cap_x = bar.right - 14
            if mat_adv > 0:
                adv_surf = font_meta.render(f"+{mat_adv}", True, TEXT_MUTED)
                adv_rect = adv_surf.get_rect(midright=(cap_x, bar.centery))
                screen.blit(adv_surf, adv_rect)
                cap_x = adv_rect.left - 6
            opp_color = not color
            for sym in reversed(captured):
                ico = mini_sprites[(opp_color, sym)]
                cap_x -= ico.get_width() - 5
                screen.blit(ico, (cap_x, bar.centery - ico.get_height() // 2))

    def _draw_board(self, screen, pygame, sprites, font_coord) -> None:
        last_move = self.history[-1].move if self.history else None
        legal_targets = set()
        if self.selected_sq is not None and not self.state.terminal:
            legal_targets = {
                m.to_square for m in self.state.board.legal_moves if m.from_square == self.selected_sq
            }
        check_sq = self.state.board.king(self.state.current_player) if self.state.board.is_check() else None

        for row in range(8):
            for col in range(8):
                file_idx = (7 - col) if self.flipped else col
                rank_idx = row if self.flipped else (7 - row)
                sq = chess.square(file_idx, rank_idx)
                is_light = (file_idx + rank_idx) % 2 == 1
                base_col = LIGHT_SQ if is_light else DARK_SQ

                if sq == self.selected_sq or (last_move is not None and sq in (last_move.from_square, last_move.to_square)):
                    sq_col = LAST_LIGHT_SQ if is_light else LAST_DARK_SQ
                else:
                    sq_col = base_col

                sx = self.board_x + col * self.sq
                sy = self.board_y + row * self.sq
                pygame.draw.rect(screen, sq_col, (sx, sy, self.sq, self.sq))

                if check_sq == sq:
                    glow = pygame.Surface((self.sq, self.sq), pygame.SRCALPHA)
                    pygame.draw.circle(glow, (*CHECK_COL, 185), (self.sq // 2, self.sq // 2), int(self.sq * 0.44))
                    screen.blit(glow, (sx, sy))

                coord_col = DARK_SQ if is_light else LIGHT_SQ
                if col == 0:
                    rank_lbl = font_coord.render(str(rank_idx + 1), True, coord_col)
                    screen.blit(rank_lbl, (sx + 4, sy + 3))
                if row == 7:
                    file_lbl = font_coord.render(chr(ord("a") + file_idx), True, coord_col)
                    screen.blit(file_lbl, (sx + self.sq - file_lbl.get_width() - 4, sy + self.sq - file_lbl.get_height() - 2))

        if legal_targets and self.selected_sq is not None:
            hint = pygame.Surface((self.sq, self.sq), pygame.SRCALPHA)
            for tsq in legal_targets:
                tx, ty = self._square_to_xy(tsq)
                hint.fill((0, 0, 0, 0))
                occupied = self.state.board.piece_at(tsq) is not None or self.state.board.is_en_passant(
                    chess.Move(self.selected_sq, tsq)
                )
                if occupied:
                    pygame.draw.circle(hint, (0, 0, 0, 48), (self.sq // 2, self.sq // 2), int(self.sq * 0.45), max(4, self.sq // 12))
                else:
                    pygame.draw.circle(hint, (0, 0, 0, 44), (self.sq // 2, self.sq // 2), max(6, self.sq // 6))
                screen.blit(hint, (tx, ty))

        for sq in chess.SQUARES:
            if sq == self.dragging_sq and self.drag_moved:
                continue
            piece = self.state.board.piece_at(sq)
            if piece is None:
                continue
            px, py = self._square_to_xy(sq)
            screen.blit(sprites[(piece.color, piece.symbol().lower())], (px, py))

        if self.dragging_sq is not None and self.drag_moved:
            piece = self.state.board.piece_at(self.dragging_sq)
            if piece is not None:
                spr = sprites[(piece.color, piece.symbol().lower())]
                screen.blit(spr, spr.get_rect(center=self.drag_pos))

        self._promo_rects = []
        if self.promotion_choices and self.promotion_target_sq is not None:
            dim = pygame.Surface((self.board_px, self.board_px), pygame.SRCALPHA)
            dim.fill((0, 0, 0, 90))
            screen.blit(dim, (self.board_x, self.board_y))

            tx, ty = self._square_to_xy(self.promotion_target_sq)
            upward = ty > self.board_y + self.board_px // 2
            mouse_pos = pygame.mouse.get_pos()
            for idx, move in enumerate(self.promotion_choices):
                ry = ty - idx * self.sq if upward else ty + idx * self.sq
                rect = pygame.Rect(tx, ry, self.sq, self.sq)
                hovered = rect.collidepoint(mouse_pos)
                bg = (255, 255, 255) if hovered else (238, 238, 234)
                pygame.draw.rect(screen, bg, rect, border_radius=4)
                pygame.draw.rect(screen, BORDER_COL, rect, 1, border_radius=4)
                sym = _SYMBOL_MAP[move.promotion or chess.QUEEN]
                screen.blit(sprites[(self.human_color, sym)], (rect.x, rect.y))
                self._promo_rects.append((rect, move))

        if self.state.terminal and not self.dismiss_modal:
            headline, reason = describe_terminal_state(self.state.board)
            card_w, card_h = 300, 154
            card = pygame.Rect(
                self.board_x + (self.board_px - card_w) // 2,
                self.board_y + (self.board_px - card_h) // 2,
                card_w,
                card_h,
            )
            overlay = pygame.Surface((self.board_px, self.board_px), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 110))
            screen.blit(overlay, (self.board_x, self.board_y))
            pygame.draw.rect(screen, PANEL_BG, card, border_radius=10)
            pygame.draw.rect(screen, ACCENT_GREEN, card, 2, border_radius=10)

            head_font = _sys_font(pygame, 26, bold=True)
            sub_font = _sys_font(pygame, 15)
            h_surf = head_font.render(headline, True, TEXT_PRIMARY)
            r_surf = sub_font.render(reason, True, TEXT_MUTED)
            screen.blit(h_surf, h_surf.get_rect(center=(card.centerx, card.y + 38)))
            screen.blit(r_surf, r_surf.get_rect(center=(card.centerx, card.y + 68)))

            rematch_rect = pygame.Rect(card.x + 24, card.y + 94, card_w - 110, 40)
            view_rect = pygame.Rect(rematch_rect.right + 10, card.y + 94, 76, 40)
            mouse_pos = pygame.mouse.get_pos()
            pygame.draw.rect(
                screen,
                ACCENT_GREEN_HOVER if rematch_rect.collidepoint(mouse_pos) else ACCENT_GREEN,
                rematch_rect,
                border_radius=6,
            )
            pygame.draw.rect(
                screen,
                BUTTON_HOVER if view_rect.collidepoint(mouse_pos) else BUTTON_BG,
                view_rect,
                border_radius=6,
            )
            rm_lbl = sub_font.render("Rematch", True, (255, 255, 255))
            vw_lbl = sub_font.render("Board", True, TEXT_PRIMARY)
            screen.blit(rm_lbl, rm_lbl.get_rect(center=rematch_rect.center))
            screen.blit(vw_lbl, vw_lbl.get_rect(center=view_rect.center))
            self._clickable_rects["rematch"] = rematch_rect
            self._clickable_rects["dismiss_modal"] = view_rect

    def _draw_sidebar(self, screen, pygame, font_title, font_body, font_small) -> None:
        panel = pygame.Rect(self.sidebar_x, self.pad, self.sidebar_w, self.win_h - 2 * self.pad)
        pygame.draw.rect(screen, PANEL_BG, panel, border_radius=8)
        pygame.draw.rect(screen, BORDER_COL, panel, 1, border_radius=8)

        x0 = panel.x + 14
        w0 = panel.width - 28
        y = panel.y + 14

        screen.blit(font_title.render("AlphaZero Eval", True, TEXT_PRIMARY), (x0, y))
        y += 26
        arch = f"{self.checkpoint_path.name} · {self.network.channels}ch/{self.network.blocks}blk"
        if self.network.wdl_value:
            arch += " · WDL"
        screen.blit(font_small.render(arch, True, TEXT_MUTED), (x0, y))
        y += 24
        pygame.draw.line(screen, BORDER_COL, (x0, y), (x0 + w0, y), 1)
        y += 12

        mcts_box = pygame.Rect(x0, y, w0, 114)
        pygame.draw.rect(screen, CARD_BG, mcts_box, border_radius=6)
        pygame.draw.rect(screen, BORDER_COL, mcts_box, 1, border_radius=6)
        screen.blit(font_small.render("MCTS Policy Breakdown", True, TEXT_MUTED), (mcts_box.x + 10, mcts_box.y + 8))

        if self.last_mcts_summary and self.last_mcts_summary["top_moves"]:
            visits_lbl = f"{self.last_mcts_summary['total_visits']} visits"
            v_surf = font_small.render(visits_lbl, True, TEXT_MUTED)
            screen.blit(v_surf, (mcts_box.right - v_surf.get_width() - 10, mcts_box.y + 8))

            row_y = mcts_box.y + 30
            for san, _, pct, q_w in self.last_mcts_summary["top_moves"]:
                screen.blit(font_body.render(san, True, TEXT_PRIMARY), (mcts_box.x + 12, row_y))
                bar_bg = pygame.Rect(mcts_box.x + 86, row_y + 5, 130, 10)
                pygame.draw.rect(screen, (52, 50, 46), bar_bg, border_radius=4)
                fill_w = max(3, int(round(bar_bg.width * pct)))
                pygame.draw.rect(screen, ACCENT_GREEN, (bar_bg.x, bar_bg.y, fill_w, bar_bg.height), border_radius=4)
                stat = font_small.render(f"{pct * 100:4.0f}% ({q_w:+.2f})", True, TEXT_MUTED)
                screen.blit(stat, (mcts_box.right - stat.get_width() - 10, row_y + 1))
                row_y += 26
        else:
            hint = "Waiting for AI search..." if self._ai_thinking else "Make a move to inspect MCTS search"
            screen.blit(font_small.render(hint, True, TEXT_MUTED), (mcts_box.x + 12, mcts_box.y + 46))
        y = mcts_box.bottom + 12

        controls_h = 152
        moves_h = panel.bottom - y - controls_h - 14
        moves_box = pygame.Rect(x0, y, w0, max(120, moves_h))
        pygame.draw.rect(screen, CARD_BG, moves_box, border_radius=6)
        pygame.draw.rect(screen, BORDER_COL, moves_box, 1, border_radius=6)
        self._clickable_rects["moves_box"] = moves_box

        row_h = 24
        max_rows = max(1, (moves_box.height - 12) // row_h)
        total_rows = (len(self.history) + 1) // 2
        self.move_scroll = max(0, min(self.move_scroll, max(0, total_rows - max_rows)))

        if not self.history:
            empty_lbl = font_small.render("1.  —", True, TEXT_MUTED)
            screen.blit(empty_lbl, (moves_box.x + 12, moves_box.y + 12))
        else:
            for vis_i in range(max_rows):
                r_idx = self.move_scroll + vis_i
                if r_idx >= total_rows:
                    break
                ry = moves_box.y + 6 + vis_i * row_h
                if r_idx % 2 == 1:
                    pygame.draw.rect(screen, ROW_ALT_BG, (moves_box.x + 2, ry, moves_box.width - 4, row_h))
                num_surf = font_small.render(f"{r_idx + 1}.", True, TEXT_MUTED)
                screen.blit(num_surf, (moves_box.x + 10, ry + 4))

                w_idx = r_idx * 2
                b_idx = w_idx + 1
                for col_i, m_idx in enumerate((w_idx, b_idx)):
                    if m_idx >= len(self.history):
                        continue
                    cx = moves_box.x + (54 if col_i == 0 else 172)
                    is_latest = m_idx == len(self.history) - 1
                    if is_latest:
                        pygame.draw.rect(screen, (72, 86, 54), (cx - 6, ry + 2, 102, row_h - 4), border_radius=4)
                    m_surf = font_body.render(self.history[m_idx].san, True, TEXT_PRIMARY if is_latest else (214, 212, 206))
                    screen.blit(m_surf, (cx, ry + 3))

        cy = moves_box.bottom + 12
        mouse_pos = pygame.mouse.get_pos()

        def draw_btn(key: str, rect, label: str, primary: bool = False) -> None:
            hov = rect.collidepoint(mouse_pos)
            col = (ACCENT_GREEN_HOVER if hov else ACCENT_GREEN) if primary else (BUTTON_HOVER if hov else BUTTON_BG)
            pygame.draw.rect(screen, col, rect, border_radius=6)
            txt = font_body.render(label, True, (255, 255, 255) if primary else TEXT_PRIMARY)
            screen.blit(txt, txt.get_rect(center=rect.center))
            self._clickable_rects[key] = rect

        half_w = (w0 - 8) // 2
        draw_btn("new_game", pygame.Rect(x0, cy, half_w, 38), "New Game", primary=True)
        side_label = "Play Black" if self.human_color == chess.WHITE else "Play White"
        draw_btn("switch_side", pygame.Rect(x0 + half_w + 8, cy, half_w, 38), side_label)

        cy += 46
        draw_btn("undo", pygame.Rect(x0, cy, half_w, 36), "Undo Move")
        draw_btn("flip", pygame.Rect(x0 + half_w + 8, cy, half_w, 36), "Flip Board")

        cy += 44
        sim_label_rect = pygame.Rect(x0, cy, w0 - 84, 34)
        pygame.draw.rect(screen, CARD_BG, sim_label_rect, border_radius=6)
        pygame.draw.rect(screen, BORDER_COL, sim_label_rect, 1, border_radius=6)
        sim_surf = font_small.render(f"MCTS Sims: {self.simulations}", True, TEXT_PRIMARY)
        screen.blit(sim_surf, sim_surf.get_rect(center=sim_label_rect.center))
        draw_btn("sims_down", pygame.Rect(sim_label_rect.right + 6, cy, 36, 34), "−")
        draw_btn("sims_up", pygame.Rect(sim_label_rect.right + 48, cy, 36, 34), "+")

        if self._pending_error:
            err = font_small.render(f"Search error: {self._pending_error[:36]}", True, CHECK_COL)
            screen.blit(err, (x0, panel.bottom - 18))

    def run(self) -> None:
        import pygame

        pygame.init()
        screen = pygame.display.set_mode((self.win_w, self.win_h))
        pygame.display.set_caption("AlphaZero Chess — Eval vs MCTS")
        clock = pygame.time.Clock()

        sprites = build_piece_sprites(self.sq)
        mini_sprites = build_piece_sprites(22)
        font_title = _sys_font(pygame, 20, bold=True)
        font_name = _sys_font(pygame, 16, bold=True)
        font_body = _sys_font(pygame, 15, bold=False)
        font_small = _sys_font(pygame, 12, bold=False)
        font_coord = _sys_font(pygame, max(11, self.sq // 6), bold=True)

        self._start_ai_search_if_needed()
        running = True

        while running:
            self._consume_ai_result()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.selected_sq = None
                        self.promotion_choices = None
                    elif event.key == pygame.K_f:
                        self.flipped = not self.flipped
                    elif event.key == pygame.K_n:
                        self._new_game(swap_color=False)
                    elif event.key in (pygame.K_z, pygame.K_u):
                        self._undo_move()
                elif event.type == pygame.MOUSEWHEEL:
                    moves_box = self._clickable_rects.get("moves_box")
                    if moves_box and moves_box.collidepoint(pygame.mouse.get_pos()):
                        self.move_scroll = max(0, self.move_scroll - event.y)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    pos = event.pos
                    if self.state.terminal and not self.dismiss_modal:
                        if self._clickable_rects.get("rematch") and self._clickable_rects["rematch"].collidepoint(pos):
                            self._new_game(swap_color=False)
                            continue
                        if self._clickable_rects.get("dismiss_modal") and self._clickable_rects["dismiss_modal"].collidepoint(pos):
                            self.dismiss_modal = True
                            continue

                    if self._clickable_rects.get("new_game") and self._clickable_rects["new_game"].collidepoint(pos):
                        self._new_game(swap_color=False)
                    elif self._clickable_rects.get("switch_side") and self._clickable_rects["switch_side"].collidepoint(pos):
                        self._new_game(swap_color=True)
                    elif self._clickable_rects.get("undo") and self._clickable_rects["undo"].collidepoint(pos):
                        self._undo_move()
                    elif self._clickable_rects.get("flip") and self._clickable_rects["flip"].collidepoint(pos):
                        self.flipped = not self.flipped
                    elif self._clickable_rects.get("sims_down") and self._clickable_rects["sims_down"].collidepoint(pos):
                        self._adjust_sims(-1)
                    elif self._clickable_rects.get("sims_up") and self._clickable_rects["sims_up"].collidepoint(pos):
                        self._adjust_sims(1)
                    else:
                        self._handle_board_press(pos)
                elif event.type == pygame.MOUSEMOTION:
                    if self.dragging_sq is not None:
                        self.drag_pos = event.pos
                        if abs(event.pos[0] - self.drag_origin[0]) > 6 or abs(event.pos[1] - self.drag_origin[1]) > 6:
                            self.drag_moved = True
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    self._handle_board_release(event.pos)

            self._clickable_rects = {}
            screen.fill(BG_DARK)

            cap_w, cap_b, mat_diff = compute_captured_and_material(self.state.board)
            top_color = chess.WHITE if self.flipped else chess.BLACK
            bot_color = not top_color

            self._draw_eval_bar(screen, pygame, font_small)
            self._draw_player_bar(
                screen,
                pygame,
                self.pad,
                top_color,
                cap_w if top_color == chess.WHITE else cap_b,
                mat_diff if top_color == chess.WHITE else -mat_diff,
                mini_sprites,
                font_name,
                font_small,
            )
            self._draw_board(screen, pygame, sprites, font_coord)
            self._draw_player_bar(
                screen,
                pygame,
                self.board_y + self.board_px + self.player_gap,
                bot_color,
                cap_w if bot_color == chess.WHITE else cap_b,
                mat_diff if bot_color == chess.WHITE else -mat_diff,
                mini_sprites,
                font_name,
                font_small,
            )
            self._draw_sidebar(screen, pygame, font_title, font_body, font_small)
            pygame.display.flip()
            clock.tick(60)

        with self._lock:
            self._search_gen += 1
        pygame.quit()


def run_gui(
    checkpoint: Path,
    color: str = "white",
    simulations: int = 128,
    temperature: float = 0.0,
    fpu_reduction: float = 0.25,
    use_ema: bool = True,
    bf16: bool = False,
    channels_last: bool = False,
    board_size: int = 640,
    device: Optional[str] = None,
    seed: int = 7,
) -> None:
    """Load a Chess checkpoint and launch the interactive Chess.com-style window."""
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")

    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = torch_device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp and bf16) else torch.float16
    use_cl = channels_last and torch_device.type == "cuda"

    network, config = load_network(checkpoint, torch_device, use_ema=use_ema)
    if use_cl:
        network = network.to(memory_format=torch.channels_last)
    print(
        f"[eval] Loaded {checkpoint} (iter={config.get('_iteration')}, total_games={config.get('_total_games')}, "
        f"channels={network.channels}, blocks={network.blocks}, wdl={network.wdl_value}, "
        f"ema={use_ema}, sims={simulations}, device={torch_device})",
        flush=True,
    )

    if color == "random":
        human_color = random.choice([chess.WHITE, chess.BLACK])
    elif color == "white":
        human_color = chess.WHITE
    else:
        human_color = chess.BLACK

    ui = ChessComUI(
        checkpoint_path=checkpoint,
        network=network,
        config=config,
        device=torch_device,
        human_color=human_color,
        simulations=simulations,
        temperature=temperature,
        fpu_reduction=fpu_reduction,
        amp=amp,
        amp_dtype=amp_dtype,
        channels_last=use_cl,
        board_size_px=board_size,
        seed=seed,
    )
    ui.run()

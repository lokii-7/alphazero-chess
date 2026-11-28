"""Play against a trained chess checkpoint with mouse clicks in a pygame board."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import chess

from .engine import ChessNetwork, ChessState, MCTS, MoveEncoder, visit_count_to_prob


def load_model(path: Path, device) -> ChessNetwork:
    import torch

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    network = ChessNetwork(
        channels=int(config.get("channels", 64)),
        blocks=int(config.get("blocks", 5)),
        use_se=bool(config.get("se", config.get("use_se", False))),
        use_bn=bool(config.get("bn", config.get("use_bn", False))),
        conv_policy=bool(config.get("conv_policy", False)),
        wdl_value=bool(config.get("wdl", config.get("wdl_value", False))),
    ).to(device)
    state = checkpoint["ema_model"] if "ema_model" in checkpoint else checkpoint["model"]
    network.load_state_dict(state)
    network.eval()
    return network


def choose_promotion(screen, pygame, options: List[chess.Move], cell: int) -> chess.Move:
    pieces = {chess.QUEEN: "Queen", chess.ROOK: "Rook", chess.BISHOP: "Bishop", chess.KNIGHT: "Knight"}
    buttons = []
    width = max(520, cell * 8)
    height = 130
    overlay = pygame.Surface((width, height), pygame.SRCALPHA)
    overlay.fill((20, 20, 20, 235))
    font = pygame.font.SysFont(None, 28)
    for index, move in enumerate(sorted(options, key=lambda item: item.promotion or 0)):
        x = 15 + index * ((width - 30) // len(options))
        w = (width - 45) // len(options)
        rect = pygame.Rect(x, 35, w, 55)
        buttons.append((rect, move))
        pygame.draw.rect(overlay, (210, 210, 210), rect, border_radius=6)
        label = font.render(pieces[move.promotion], True, (20, 20, 20))
        overlay.blit(label, label.get_rect(center=rect.center))
    screen.blit(overlay, (0, 8 * cell // 2 - height // 2))
    pygame.display.flip()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise SystemExit
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                x, y = event.pos
                for rect, move in buttons:
                    shifted = rect.move(0, 8 * cell // 2 - height // 2)
                    if shifted.collidepoint(x, y):
                        return move


def run(args: argparse.Namespace) -> None:
    import pygame
    import torch

    pygame.init()
    cell = args.size // 8
    screen = pygame.display.set_mode((cell * 8, cell * 8 + 54))
    pygame.display.set_caption("AlphaZero Chess")
    font = pygame.font.SysFont(None, max(22, cell // 4))
    status_font = pygame.font.SysFont(None, 24)
    clock = pygame.time.Clock()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    network = load_model(args.checkpoint, device)
    search = MCTS(network, simulations=args.simulations, device=device, amp=device.type == "cuda")
    human_color = chess.WHITE if args.color == "white" else chess.BLACK
    state = ChessState.initial()
    selected: Optional[chess.Square] = None
    running = True
    needs_redraw = True

    def square_at(pos) -> Optional[chess.Square]:
        x, y = pos
        if not (0 <= x < cell * 8 and 0 <= y < cell * 8):
            return None
        file_index, row = x // cell, y // cell
        return chess.square(file_index, 7 - row)

    def draw() -> None:
        screen.fill((35, 35, 35))
        legal_targets = set()
        if selected is not None:
            legal_targets = {move.to_square for move in state.board.legal_moves if move.from_square == selected}
        for row in range(8):
            for file_index in range(8):
                square = chess.square(file_index, 7 - row)
                light = (240, 217, 181)
                dark = (181, 136, 99)
                color = light if (file_index + row) % 2 == 0 else dark
                if square == selected:
                    color = (246, 246, 105)
                elif square in legal_targets:
                    color = (170, 210, 110)
                pygame.draw.rect(screen, color, (file_index * cell, row * cell, cell, cell))
                piece = state.board.piece_at(square)
                if piece:
                    label = piece.symbol().upper()
                    text_color = (250, 250, 250) if piece.color else (25, 25, 25)
                    outline = (25, 25, 25) if piece.color else (240, 240, 240)
                    text = font.render(label, True, text_color)
                    rect = text.get_rect(center=(file_index * cell + cell // 2, row * cell + cell // 2))
                    for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                        screen.blit(font.render(label, True, outline), rect.move(ox, oy))
                    screen.blit(text, rect)
        status = "Game over" if state.terminal else ("Your move" if state.current_player == human_color else "Thinking...")
        if state.terminal:
            outcome = state.board.outcome(claim_draw=True)
            status = f"Game over: {outcome}"
        status_text = status_font.render(status, True, (240, 240, 240))
        screen.blit(status_text, (10, cell * 8 + 15))
        pygame.display.flip()

    while running:
        if needs_redraw:
            draw()
            needs_redraw = False
        if state.terminal:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
            clock.tick(30)
            continue

        if state.current_player != human_color:
            pygame.event.pump()
            root = search.search(state, add_root_noise=False)
            assert root.n is not None
            action = int(torch.argmax(visit_count_to_prob(root.n, 0.0, state.legal_actions())).item())
            state = state.apply(action)
            selected = None
            needs_redraw = True
            continue

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                square = square_at(event.pos)
                if square is None:
                    continue
                piece = state.board.piece_at(square)
                if selected is None:
                    if piece is not None and piece.color == human_color:
                        selected = square
                        needs_redraw = True
                elif square == selected:
                    selected = None
                    needs_redraw = True
                else:
                    candidates = [move for move in state.board.legal_moves if move.from_square == selected and move.to_square == square]
                    if candidates:
                        move = candidates[0] if len(candidates) == 1 else choose_promotion(screen, pygame, candidates, cell)
                        state = state.apply_move(move)
                        selected = None
                        needs_redraw = True
                    elif piece is not None and piece.color == human_color:
                        selected = square
                        needs_redraw = True
                    else:
                        selected = None
                        needs_redraw = True
        clock.tick(30)

    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Play AlphaZero chess with cursor clicks")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/chess_rtx4050.pt"))
    parser.add_argument("--color", choices=("white", "black"), default="white")
    parser.add_argument("--simulations", type=int, default=256)
    parser.add_argument("--size", type=int, default=720)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if not args.checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")
    run(args)


if __name__ == "__main__":
    main()

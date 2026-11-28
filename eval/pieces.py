"""Procedural Staunton-style chess piece sprites rendered with 4x supersampling.

Pure ``pygame`` implementation requiring no external SVG/PNG asset files.
Each piece is drawn on a 256x256 transparent surface and downsampled via
``pygame.transform.smoothscale`` for crisp anti-aliased edges matching Chess.com's
clean Classic/Neo look.
"""

from __future__ import annotations

from typing import Dict, Tuple

_CANVAS = 256

_WHITE_FILL = (252, 250, 245)
_WHITE_SHADE = (224, 220, 210)
_WHITE_STROKE = (42, 40, 37)

_BLACK_FILL = (46, 44, 41)
_BLACK_SHADE = (28, 27, 25)
_BLACK_STROKE = (20, 19, 18)
_BLACK_DETAIL = (218, 214, 206)

_SHADOW = (0, 0, 0, 52)


def _pts(coords: Tuple[Tuple[float, float], ...], dx: float = 0.0, dy: float = 0.0) -> list[Tuple[int, int]]:
    return [(int(round((x + dx) * _CANVAS)), int(round((y + dy) * _CANVAS))) for x, y in coords]


def _px(val: float) -> int:
    return int(round(val * _CANVAS))


def _palette(is_white: bool) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
    if is_white:
        return _WHITE_FILL, _WHITE_SHADE, _WHITE_STROKE, _WHITE_STROKE
    return _BLACK_FILL, _BLACK_SHADE, _BLACK_STROKE, _BLACK_DETAIL


def _draw_base(pygame, surf, is_white: bool, width: float = 0.56, y_bottom: float = 0.88, shadow: bool = False) -> None:
    fill, shade, stroke, detail = _palette(is_white)
    left = 0.5 - width / 2.0
    right = 0.5 + width / 2.0
    if shadow:
        off = 0.018
        pygame.draw.ellipse(surf, _SHADOW, (_px(left - 0.02 + off), _px(y_bottom - 0.04 + off), _px(width + 0.04), _px(0.08)))
        return

    w = 7
    plinth = ((left, y_bottom), (right, y_bottom), (right - 0.02, y_bottom - 0.06), (left + 0.02, y_bottom - 0.06))
    pygame.draw.polygon(surf, shade, _pts(plinth))
    pygame.draw.polygon(surf, stroke, _pts(plinth), w)

    collar = ((left + 0.03, y_bottom - 0.06), (right - 0.03, y_bottom - 0.06), (right - 0.07, y_bottom - 0.12), (left + 0.07, y_bottom - 0.12))
    pygame.draw.polygon(surf, fill, _pts(collar))
    pygame.draw.polygon(surf, stroke, _pts(collar), w)
    if not is_white:
        pygame.draw.line(surf, detail, (_px(left + 0.05), _px(y_bottom - 0.07)), (_px(right - 0.05), _px(y_bottom - 0.07)), 4)


def _draw_pawn(pygame, surf, is_white: bool) -> None:
    fill, shade, stroke, _ = _palette(is_white)
    w = 7
    _draw_base(pygame, surf, is_white, width=0.50, y_bottom=0.88, shadow=True)
    pygame.draw.polygon(surf, _SHADOW, _pts(((0.37, 0.78), (0.67, 0.78), (0.58, 0.45), (0.46, 0.45)), dx=0.018, dy=0.018))
    pygame.draw.circle(surf, _SHADOW, (_px(0.518), _px(0.328)), _px(0.125))

    stem = ((0.35, 0.77), (0.65, 0.77), (0.56, 0.44), (0.44, 0.44))
    pygame.draw.polygon(surf, fill, _pts(stem))
    pygame.draw.polygon(surf, shade, _pts(((0.51, 0.77), (0.65, 0.77), (0.56, 0.44), (0.51, 0.44))))
    pygame.draw.polygon(surf, stroke, _pts(stem), w)

    pygame.draw.ellipse(surf, fill, (_px(0.37), _px(0.39), _px(0.26), _px(0.08)))
    pygame.draw.ellipse(surf, stroke, (_px(0.37), _px(0.39), _px(0.26), _px(0.08)), w)

    pygame.draw.circle(surf, fill, (_px(0.50), _px(0.30)), _px(0.12))
    pygame.draw.circle(surf, stroke, (_px(0.50), _px(0.30)), _px(0.12), w)
    _draw_base(pygame, surf, is_white, width=0.50, y_bottom=0.88)


def _draw_rook(pygame, surf, is_white: bool) -> None:
    fill, shade, stroke, detail = _palette(is_white)
    w = 7
    _draw_base(pygame, surf, is_white, width=0.56, y_bottom=0.88, shadow=True)
    body = ((0.33, 0.77), (0.67, 0.77), (0.63, 0.37), (0.37, 0.37))
    crown = (
        (0.29, 0.37), (0.71, 0.37), (0.71, 0.17), (0.62, 0.17), (0.62, 0.25),
        (0.55, 0.25), (0.55, 0.17), (0.45, 0.17), (0.45, 0.25), (0.38, 0.25),
        (0.38, 0.17), (0.29, 0.17),
    )
    pygame.draw.polygon(surf, _SHADOW, _pts(body, dx=0.018, dy=0.018))
    pygame.draw.polygon(surf, _SHADOW, _pts(crown, dx=0.018, dy=0.018))

    pygame.draw.polygon(surf, fill, _pts(body))
    pygame.draw.polygon(surf, shade, _pts(((0.52, 0.77), (0.67, 0.77), (0.63, 0.37), (0.52, 0.37))))
    pygame.draw.polygon(surf, stroke, _pts(body), w)

    pygame.draw.polygon(surf, fill, _pts(crown))
    pygame.draw.polygon(surf, stroke, _pts(crown), w)
    if not is_white:
        pygame.draw.line(surf, detail, (_px(0.35), _px(0.37)), (_px(0.65), _px(0.37)), 4)
    _draw_base(pygame, surf, is_white, width=0.56, y_bottom=0.88)


def _draw_knight(pygame, surf, is_white: bool) -> None:
    fill, shade, stroke, detail = _palette(is_white)
    w = 7
    _draw_base(pygame, surf, is_white, width=0.58, y_bottom=0.88, shadow=True)
    profile = (
        (0.30, 0.77), (0.72, 0.77), (0.73, 0.56), (0.70, 0.36), (0.60, 0.21),
        (0.52, 0.13), (0.46, 0.20), (0.38, 0.14), (0.37, 0.23), (0.23, 0.38),
        (0.21, 0.47), (0.28, 0.51), (0.36, 0.48), (0.44, 0.45), (0.41, 0.57),
        (0.32, 0.67),
    )
    pygame.draw.polygon(surf, _SHADOW, _pts(profile, dx=0.018, dy=0.018))
    pygame.draw.polygon(surf, fill, _pts(profile))
    mane = ((0.54, 0.22), (0.67, 0.37), (0.69, 0.56), (0.66, 0.76), (0.56, 0.76), (0.58, 0.53), (0.52, 0.33))
    pygame.draw.polygon(surf, shade, _pts(mane))
    pygame.draw.polygon(surf, stroke, _pts(profile), w)

    eye_col = detail if not is_white else stroke
    pygame.draw.circle(surf, eye_col, (_px(0.39), _px(0.31)), _px(0.023))
    pygame.draw.circle(surf, eye_col, (_px(0.265), _px(0.435)), _px(0.014))
    if not is_white:
        pygame.draw.lines(surf, detail, False, _pts(((0.55, 0.23), (0.64, 0.37), (0.66, 0.58))), 4)
    _draw_base(pygame, surf, is_white, width=0.58, y_bottom=0.88)


def _draw_bishop(pygame, surf, is_white: bool) -> None:
    fill, shade, stroke, detail = _palette(is_white)
    w = 7
    _draw_base(pygame, surf, is_white, width=0.54, y_bottom=0.88, shadow=True)
    body = ((0.35, 0.77), (0.65, 0.77), (0.58, 0.49), (0.42, 0.49))
    mitre = ((0.41, 0.50), (0.59, 0.50), (0.65, 0.35), (0.59, 0.22), (0.50, 0.16), (0.41, 0.22), (0.35, 0.35))

    pygame.draw.polygon(surf, _SHADOW, _pts(body, dx=0.018, dy=0.018))
    pygame.draw.polygon(surf, _SHADOW, _pts(mitre, dx=0.018, dy=0.018))
    pygame.draw.circle(surf, _SHADOW, (_px(0.518), _px(0.138)), _px(0.04))

    pygame.draw.polygon(surf, fill, _pts(body))
    pygame.draw.polygon(surf, shade, _pts(((0.51, 0.77), (0.65, 0.77), (0.58, 0.49), (0.51, 0.49))))
    pygame.draw.polygon(surf, stroke, _pts(body), w)

    pygame.draw.polygon(surf, fill, _pts(mitre))
    pygame.draw.polygon(surf, stroke, _pts(mitre), w)

    pygame.draw.ellipse(surf, fill, (_px(0.37), _px(0.46), _px(0.26), _px(0.07)))
    pygame.draw.ellipse(surf, stroke, (_px(0.37), _px(0.46), _px(0.26), _px(0.07)), w)

    pygame.draw.circle(surf, fill, (_px(0.50), _px(0.125)), _px(0.04))
    pygame.draw.circle(surf, stroke, (_px(0.50), _px(0.125)), _px(0.04), w)

    mark_col = detail if not is_white else stroke
    pygame.draw.line(surf, mark_col, (_px(0.46), _px(0.29)), (_px(0.54), _px(0.37)), 7)
    pygame.draw.line(surf, mark_col, (_px(0.44), _px(0.33)), (_px(0.56), _px(0.33)), 6)
    _draw_base(pygame, surf, is_white, width=0.54, y_bottom=0.88)


def _draw_queen(pygame, surf, is_white: bool) -> None:
    fill, shade, stroke, detail = _palette(is_white)
    w = 7
    _draw_base(pygame, surf, is_white, width=0.60, y_bottom=0.88, shadow=True)
    crown = (
        (0.31, 0.77), (0.69, 0.77), (0.79, 0.30), (0.64, 0.47),
        (0.65, 0.22), (0.55, 0.44), (0.50, 0.18), (0.45, 0.44),
        (0.35, 0.22), (0.36, 0.47), (0.21, 0.30),
    )
    tips = ((0.20, 0.28), (0.34, 0.20), (0.50, 0.155), (0.66, 0.20), (0.80, 0.28))

    pygame.draw.polygon(surf, _SHADOW, _pts(crown, dx=0.018, dy=0.018))
    for tx, ty in tips:
        pygame.draw.circle(surf, _SHADOW, (_px(tx + 0.018), _px(ty + 0.018)), _px(0.036))

    pygame.draw.polygon(surf, fill, _pts(crown))
    pygame.draw.polygon(surf, shade, _pts(((0.51, 0.77), (0.69, 0.77), (0.79, 0.30), (0.64, 0.47), (0.51, 0.56))))
    pygame.draw.polygon(surf, stroke, _pts(crown), w)

    for tx, ty in tips:
        pygame.draw.circle(surf, fill, (_px(tx), _px(ty)), _px(0.035))
        pygame.draw.circle(surf, stroke, (_px(tx), _px(ty)), _px(0.035), w - 1)

    if not is_white:
        pygame.draw.arc(surf, detail, (_px(0.32), _px(0.61), _px(0.36), _px(0.09)), 0.1, 3.04, 4)
    _draw_base(pygame, surf, is_white, width=0.60, y_bottom=0.88)


def _draw_king(pygame, surf, is_white: bool) -> None:
    fill, shade, stroke, detail = _palette(is_white)
    w = 7
    _draw_base(pygame, surf, is_white, width=0.60, y_bottom=0.88, shadow=True)
    body = (
        (0.31, 0.77), (0.69, 0.77), (0.76, 0.45), (0.69, 0.32),
        (0.57, 0.32), (0.50, 0.40), (0.43, 0.32), (0.31, 0.32), (0.24, 0.45),
    )
    pygame.draw.polygon(surf, _SHADOW, _pts(body, dx=0.018, dy=0.018))
    pygame.draw.rect(surf, _SHADOW, (_px(0.475 + 0.018), _px(0.11 + 0.018), _px(0.05), _px(0.19)))
    pygame.draw.rect(surf, _SHADOW, (_px(0.415 + 0.018), _px(0.165 + 0.018), _px(0.17), _px(0.05)))

    cross_col = stroke if is_white else _BLACK_FILL
    cross_outline = stroke if is_white else _BLACK_DETAIL
    pygame.draw.rect(surf, fill, (_px(0.475), _px(0.11), _px(0.05), _px(0.20)))
    pygame.draw.rect(surf, fill, (_px(0.415), _px(0.16), _px(0.17), _px(0.05)))
    pygame.draw.rect(surf, cross_col, (_px(0.475), _px(0.11), _px(0.05), _px(0.20)), 5)
    pygame.draw.rect(surf, cross_col, (_px(0.415), _px(0.16), _px(0.17), _px(0.05)), 5)
    if not is_white:
        pygame.draw.line(surf, cross_outline, (_px(0.50), _px(0.13)), (_px(0.50), _px(0.29)), 5)
        pygame.draw.line(surf, cross_outline, (_px(0.43), _px(0.185)), (_px(0.57), _px(0.185)), 5)

    pygame.draw.polygon(surf, fill, _pts(body))
    pygame.draw.polygon(surf, shade, _pts(((0.51, 0.77), (0.69, 0.77), (0.76, 0.45), (0.69, 0.32), (0.57, 0.32), (0.50, 0.40))))
    pygame.draw.polygon(surf, stroke, _pts(body), w)

    rib_col = stroke if is_white else detail
    pygame.draw.line(surf, rib_col, (_px(0.50), _px(0.40)), (_px(0.50), _px(0.75)), 5)
    if not is_white:
        pygame.draw.arc(surf, detail, (_px(0.32), _px(0.61), _px(0.36), _px(0.09)), 0.1, 3.04, 4)
    _draw_base(pygame, surf, is_white, width=0.60, y_bottom=0.88)


_DRAWERS = {
    "p": _draw_pawn,
    "r": _draw_rook,
    "n": _draw_knight,
    "b": _draw_bishop,
    "q": _draw_queen,
    "k": _draw_king,
}


def build_piece_sprites(square_size: int) -> Dict[Tuple[bool, str], "object"]:
    """Return ``{(is_white, symbol_lower): pygame.Surface}`` scaled to ``square_size``."""
    import pygame

    sprites: Dict[Tuple[bool, str], object] = {}
    for is_white in (True, False):
        for symbol, drawer in _DRAWERS.items():
            hi_res = pygame.Surface((_CANVAS, _CANVAS), pygame.SRCALPHA)
            drawer(pygame, hi_res, is_white)
            sprites[(is_white, symbol)] = pygame.transform.smoothscale(hi_res, (square_size, square_size))
    return sprites

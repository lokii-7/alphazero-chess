"""A complete chess environment and AlphaZero-style search/training core.

The environment delegates rule correctness to ``python-chess`` and uses the
AlphaZero 8x8x73 action space (4,672 policy outputs).  Board tensors are kept
from the side-to-move perspective, which makes one network usable for both
colors.  The implementation intentionally keeps the game logic on CPU and
neural evaluation on the selected device; this is a good fit for laptop GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import struct
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import chess
import torch
from torch import nn
import torch.nn.functional as F


WHITE = chess.WHITE
BLACK = chess.BLACK
ACTION_PLANES = 73
ACTION_SIZE = 8 * 8 * ACTION_PLANES
HISTORY_LENGTH = 8
INPUT_CHANNELS = 119

# Queen-like directions in the canonical, side-to-move coordinate system.
_DIRECTIONS: Tuple[Tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, 1), (1, 1),
    (1, 0), (1, -1), (0, -1), (-1, -1),
)
_KNIGHT_DELTAS: Tuple[Tuple[int, int], ...] = (
    (-1, 2), (1, 2), (-2, 1), (2, 1),
    (-2, -1), (2, -1), (-1, -2), (1, -2),
)
_UNDERPROMOTION_PIECES = (chess.KNIGHT, chess.BISHOP, chess.ROOK)
_PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
_PIECE_TO_PLANE = {piece: idx for idx, piece in enumerate(_PIECE_TYPES)}

# Map chess.Move.promotion (None, 2, 3, 4, 5) to dense index 0..4 for LUT.
_PROMO_TO_IDX = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}


def _build_move_luts() -> Tuple[
    List[int],
    Tuple[List[Optional[Tuple[int, int, Optional[chess.PieceType]]]], List[Optional[Tuple[int, int, Optional[chess.PieceType]]]]],
]:
    encode_lut = [-1] * (2 * 64 * 64 * 5)
    decode_lut_white: List[Optional[Tuple[int, int, Optional[chess.PieceType]]]] = [None] * ACTION_SIZE
    decode_lut_black: List[Optional[Tuple[int, int, Optional[chess.PieceType]]]] = [None] * ACTION_SIZE

    def to_local(square: int, is_white: bool) -> Tuple[int, int]:
        file_index = square & 7
        rank_index = square >> 3
        if is_white:
            return file_index, rank_index
        return 7 - file_index, 7 - rank_index

    def from_local(file_index: int, rank_index: int, is_white: bool) -> int:
        if is_white:
            return (rank_index << 3) | file_index
        return ((7 - rank_index) << 3) | (7 - file_index)

    for is_white in (True, False):
        p_offset = 0 if is_white else 20480
        decode_target = decode_lut_white if is_white else decode_lut_black

        for action in range(ACTION_SIZE):
            local_from, plane = divmod(action, ACTION_PLANES)
            from_rank, from_file = divmod(local_from, 8)
            promotion: Optional[chess.PieceType] = None
            if plane < 56:
                direction, distance_index = divmod(plane, 7)
                dx, dy = _DIRECTIONS[direction]
                distance = distance_index + 1
            elif plane < 64:
                dx, dy = _KNIGHT_DELTAS[plane - 56]
                distance = 1
            else:
                under_plane = plane - 64
                dx = under_plane // 3 - 1
                dy = 1
                promotion = _UNDERPROMOTION_PIECES[under_plane % 3]
                distance = 1
            to_file = from_file + dx * distance
            to_rank = from_rank + dy * distance
            if 0 <= to_file < 8 and 0 <= to_rank < 8:
                from_sq = from_local(from_file, from_rank, is_white)
                to_sq = from_local(to_file, to_rank, is_white)
                decode_target[action] = (from_sq, to_sq, promotion)

        for from_sq in range(64):
            from_file, from_rank = to_local(from_sq, is_white)
            local_from = from_rank * 8 + from_file
            for to_sq in range(64):
                if from_sq == to_sq:
                    continue
                to_file, to_rank = to_local(to_sq, is_white)
                dx, dy = to_file - from_file, to_rank - from_rank
                base_idx = p_offset + from_sq * 320 + to_sq * 5

                # Normal / queen-promotion moves
                if (abs(dx), abs(dy)) in ((1, 2), (2, 1)):
                    plane = 56 + _KNIGHT_DELTAS.index((dx, dy))
                    action = local_from * ACTION_PLANES + plane
                    encode_lut[base_idx] = action
                    encode_lut[base_idx + 4] = action
                else:
                    distance = max(abs(dx), abs(dy))
                    step_x = 0 if dx == 0 else (1 if dx > 0 else -1)
                    step_y = 0 if dy == 0 else (1 if dy > 0 else -1)
                    if dx == 0 or dy == 0 or abs(dx) == abs(dy):
                        plane = _DIRECTIONS.index((step_x, step_y)) * 7 + distance - 1
                        action = local_from * ACTION_PLANES + plane
                        encode_lut[base_idx] = action
                        if dy == 1 and dx in (-1, 0, 1):
                            encode_lut[base_idx + 4] = action

                # Underpromotions
                if dy == 1 and dx in (-1, 0, 1):
                    for promo_i, promo_piece in enumerate(_UNDERPROMOTION_PIECES):
                        plane = 64 + (dx + 1) * 3 + promo_i
                        encode_lut[base_idx + _PROMO_TO_IDX[promo_piece]] = local_from * ACTION_PLANES + plane

    return encode_lut, (decode_lut_black, decode_lut_white)


_ENCODE_LUT, _DECODE_LUTS = _build_move_luts()


class MoveEncoder:
    """Encode legal chess moves into AlphaZero's 4,672-action space."""

    @staticmethod
    def _to_local(square: chess.Square, player: chess.Color) -> Tuple[int, int]:
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)
        if player == chess.WHITE:
            return file_index, rank_index
        return 7 - file_index, 7 - rank_index

    @staticmethod
    def _from_local(file_index: int, rank_index: int, player: chess.Color) -> chess.Square:
        if not (0 <= file_index < 8 and 0 <= rank_index < 8):
            raise ValueError("local square is outside the board")
        if player == chess.WHITE:
            return chess.square(file_index, rank_index)
        return chess.square(7 - file_index, 7 - rank_index)

    @classmethod
    def encode(cls, move: chess.Move, player: chess.Color) -> int:
        promo_idx = _PROMO_TO_IDX.get(move.promotion, -1)
        if promo_idx < 0:
            raise ValueError(f"unsupported promotion piece: {move.promotion}")
        p_offset = 0 if player == chess.WHITE else 20480
        action = _ENCODE_LUT[p_offset + move.from_square * 320 + move.to_square * 5 + promo_idx]
        if action < 0:
            raise ValueError(f"invalid move geometry: {move}")
        return action

    @classmethod
    def decode(cls, action: int, board: chess.Board) -> chess.Move:
        if not 0 <= action < ACTION_SIZE:
            raise ValueError(f"action must be in [0, {ACTION_SIZE}), got {action}")
        decoded = _DECODE_LUTS[1 if board.turn == chess.WHITE else 0][action]
        if decoded is None:
            raise ValueError("local square is outside the board")
        from_square, to_square, promotion = decoded
        # Queen promotions share the queen-like one-step plane.  No other
        # legal move can have a pawn moving to the back rank without promotion.
        if promotion is None and (to_square >> 3) in (0, 7):
            if board.piece_type_at(from_square) == chess.PAWN:
                promotion = chess.QUEEN
        return chess.Move(from_square, to_square, promotion=promotion)

    @classmethod
    def legal_actions(cls, board: chess.Board) -> List[int]:
        p_offset = 0 if board.turn == chess.WHITE else 20480
        lut = _ENCODE_LUT
        promo_map = _PROMO_TO_IDX
        return [
            lut[p_offset + move.from_square * 320 + move.to_square * 5 + promo_map[move.promotion]]
            for move in board.legal_moves
        ]


def _canonical_square(square: chess.Square, player: chess.Color) -> Tuple[int, int]:
    """Return (tensor_row, tensor_col) for a square in the player's view."""
    file_index, rank_index = MoveEncoder._to_local(square, player)
    return 7 - rank_index, file_index


_BYTE_BITS = torch.tensor(
    [[(byte >> bit) & 1 for bit in range(8)] for byte in range(256)],
    dtype=torch.uint8,
)
_STRUCT_12Q = struct.Struct(">12Q")


def _white_board_planes(board: chess.Board) -> torch.Tensor:
    """Return (12, 8, 8) uint8 piece planes in White's orientation."""
    occ_w = board.occupied_co[chess.WHITE]
    occ_b = board.occupied_co[chess.BLACK]
    p, n, b, r, q, k = (
        board.pawns,
        board.knights,
        board.bishops,
        board.rooks,
        board.queens,
        board.kings,
    )
    buf = bytearray(
        _STRUCT_12Q.pack(
            p & occ_w,
            n & occ_w,
            b & occ_w,
            r & occ_w,
            q & occ_w,
            k & occ_w,
            p & occ_b,
            n & occ_b,
            b & occ_b,
            r & occ_b,
            q & occ_b,
            k & occ_b,
        )
    )
    idx = torch.frombuffer(buf, dtype=torch.uint8).long()
    return _BYTE_BITS[idx].view(12, 8, 8)


@dataclass
class ChessState:
    """A full-rule chess position plus up to seven previous positions."""

    board: chess.Board
    history_planes: Tuple[torch.Tensor, ...] = ()
    rep_keys: Optional[Tuple[tuple, ...]] = None
    _legal_moves_cached: Optional[Tuple[chess.Move, ...]] = field(default=None, init=False, repr=False)
    _terminal_checked: bool = field(default=False, init=False, repr=False)
    _terminal_cached: bool = field(default=False, init=False, repr=False)
    _winner_cached: Optional[chess.Color] = field(default=None, init=False, repr=False)
    _rep_count_cached: Optional[int] = field(default=None, init=False, repr=False)
    _legal_actions_cached: Optional[List[int]] = field(default=None, init=False, repr=False)
    _action_move_map_cached: Optional[Dict[int, chess.Move]] = field(default=None, init=False, repr=False)
    _white_planes_cached: Optional[torch.Tensor] = field(default=None, init=False, repr=False)
    _encoded_cached: Optional[torch.Tensor] = field(default=None, init=False, repr=False)
    _encoded_half_cached: Optional[torch.Tensor] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.rep_keys is None:
            self.rep_keys = (self.board._transposition_key(),)

    @classmethod
    def initial(cls) -> "ChessState":
        return cls(chess.Board())

    @property
    def current_player(self) -> chess.Color:
        return self.board.turn

    def _rep_count(self) -> int:
        if self._rep_count_cached is None:
            assert self.rep_keys is not None
            key = self.rep_keys[-1]
            self._rep_count_cached = self.rep_keys.count(key)
        return self._rep_count_cached

    def _check_terminal(self) -> None:
        if self._terminal_checked:
            return
        self._terminal_checked = True
        if self.board.is_insufficient_material():
            self._terminal_cached = True
            self._winner_cached = None
            return
        if self._legal_moves_cached is None:
            self._legal_moves_cached = tuple(self.board.legal_moves)
        if not self._legal_moves_cached:
            self._terminal_cached = True
            self._winner_cached = (not self.board.turn) if self.board.is_check() else None
            return
        if self.board.halfmove_clock >= 100 or self._rep_count() >= 3:
            self._terminal_cached = True
            self._winner_cached = None
            return
        self._terminal_cached = False
        self._winner_cached = None

    @property
    def terminal(self) -> bool:
        self._check_terminal()
        return self._terminal_cached

    def _get_legal_moves(self) -> Tuple[chess.Move, ...]:
        self._check_terminal()
        if self._terminal_cached:
            return ()
        assert self._legal_moves_cached is not None
        return self._legal_moves_cached

    def legal_actions(self) -> List[int]:
        if self._legal_actions_cached is None:
            moves = self._get_legal_moves()
            if not moves:
                self._legal_actions_cached = []
            else:
                p_offset = 0 if self.board.turn == chess.WHITE else 20480
                lut = _ENCODE_LUT
                promo_map = _PROMO_TO_IDX
                self._legal_actions_cached = [
                    lut[p_offset + m.from_square * 320 + m.to_square * 5 + promo_map[m.promotion]]
                    for m in moves
                ]
        return self._legal_actions_cached

    def _get_action_move_map(self) -> Dict[int, chess.Move]:
        if self._action_move_map_cached is None:
            self._action_move_map_cached = dict(zip(self.legal_actions(), self._get_legal_moves()))
        return self._action_move_map_cached

    def _white_planes(self) -> torch.Tensor:
        if self._white_planes_cached is None:
            self._white_planes_cached = _white_board_planes(self.board)
        return self._white_planes_cached

    def apply(self, action: int) -> "ChessState":
        if self.terminal:
            raise ValueError("cannot play after the game has ended")
        move = self._get_action_move_map().get(action)
        if move is None:
            decoded = MoveEncoder.decode(action, self.board)
            raise ValueError(f"action {action} decoded to illegal move {decoded.uci()}")
        next_board = self.board.copy(stack=False)
        next_board.push(move)
        next_key = next_board._transposition_key()
        if next_board.halfmove_clock == 0 or next_board.castling_rights != self.board.castling_rights:
            next_rep_keys: Tuple[tuple, ...] = (next_key,)
        else:
            assert self.rep_keys is not None
            next_rep_keys = self.rep_keys + (next_key,)
        next_history = (self._white_planes(),) + self.history_planes[: HISTORY_LENGTH - 1]
        return ChessState(next_board, next_history, next_rep_keys)

    def apply_move(self, move: chess.Move) -> "ChessState":
        return self.apply(MoveEncoder.encode(move, self.board.turn))

    def outcome_for(self, player: chess.Color) -> float:
        self._check_terminal()
        if not self._terminal_cached or self._winner_cached is None:
            return 0.0
        return 1.0 if self._winner_cached == player else -1.0

    def terminal_value(self) -> float:
        return self.outcome_for(self.current_player)

    def encode(self) -> torch.Tensor:
        """Return a 119x8x8 side-to-move-perspective observation."""
        if self._encoded_cached is not None:
            return self._encoded_cached

        player = self.current_player
        planes = torch.empty((INPUT_CHANNELS, 8, 8), dtype=torch.float32)

        frames = (self._white_planes(),) + self.history_planes[: HISTORY_LENGTH - 1]
        stacked = torch.stack(frames)  # (F, 12, 8, 8) uint8
        if player == chess.BLACK:
            stacked = torch.cat((stacked[:, 6:12], stacked[:, 0:6]), dim=1).flip(-2, -1)
        num_frames = stacked.shape[0]
        filled_planes = num_frames * 12
        planes[:filled_planes] = stacked.reshape(filled_planes, 8, 8)
        offset = HISTORY_LENGTH * 12
        if filled_planes < offset:
            planes[filled_planes:offset].zero_()

        legal_moves = self._get_legal_moves()
        captures = False
        promotions = False
        castling = False
        en_passant = False
        board = self.board
        for move in legal_moves:
            if not captures and board.is_capture(move):
                captures = True
            if not promotions and move.promotion is not None:
                promotions = True
            if not castling and board.is_castling(move):
                castling = True
            if not en_passant and board.is_en_passant(move):
                en_passant = True
            if captures and promotions and castling and en_passant:
                break

        kings_bb = board.kings
        own_non_king = float((board.occupied_co[player] & ~kings_bb).bit_count())
        opp_non_king = float((board.occupied_co[not player] & ~kings_bb).bit_count())

        meta = torch.tensor(
            [
                float(board.has_kingside_castling_rights(player)),
                float(board.has_queenside_castling_rights(player)),
                float(board.has_kingside_castling_rights(not player)),
                float(board.has_queenside_castling_rights(not player)),
                0.0,  # ep_square set below
                min(board.halfmove_clock / 100.0, 1.0),
                min(board.fullmove_number / 200.0, 1.0),
                float(board.is_check()),
                float(self._rep_count() >= 2),
                1.0 if player == chess.WHITE else 0.0,
                float(board.is_insufficient_material()),
                0.0,
                0.0,
                min(len(legal_moves) / 64.0, 1.0),
                float(captures),
                float(promotions),
                float(castling),
                float(en_passant),
                min(own_non_king / 15.0, 1.0),
                min(opp_non_king / 15.0, 1.0),
                1.0,
                0.0,
                0.0,
            ],
            dtype=torch.float32,
        )
        planes[offset:] = meta.view(INPUT_CHANNELS - offset, 1, 1)
        if board.ep_square is not None:
            row, col = _canonical_square(board.ep_square, player)
            planes[offset + 4, row, col] = 1.0

        self._encoded_cached = planes
        return planes

    def encode_half(self) -> torch.Tensor:
        """Return and cache a float16 copy of ``encode()``."""
        if self._encoded_half_cached is None:
            self._encoded_half_cached = self.encode().half()
        return self._encoded_half_cached


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels * 2)
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=(-2, -1))
        scale_shift = self.fc2(F.relu(self.fc1(pooled)))
        scale, shift = scale_shift.split(self.channels, dim=-1)
        scale = torch.sigmoid(scale).unsqueeze(-1).unsqueeze(-1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)
        return x * scale + shift


def _make_norm(channels: int, use_bn: bool, groups: int = 8) -> nn.Module:
    if use_bn:
        return nn.BatchNorm2d(channels)
    return nn.GroupNorm(min(groups, channels) if channels >= groups else 1, channels)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, use_se: bool = False, use_bn: bool = False) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = _make_norm(channels, use_bn, groups=8)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = _make_norm(channels, use_bn, groups=8)
        self.se = SEBlock(channels) if use_se else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        if self.se is not None:
            x = self.se(x)
        return F.relu(x + residual)


class ChessNetwork(nn.Module):
    """Compact chess policy/value network sized for laptop or datacenter GPUs."""

    def __init__(
        self,
        channels: int = 64,
        blocks: int = 5,
        use_se: bool = False,
        use_bn: bool = False,
        conv_policy: bool = False,
        wdl_value: bool = False,
    ) -> None:
        super().__init__()
        if channels < 8 or channels % 8:
            raise ValueError("channels must be at least 8 and divisible by 8")
        if blocks < 1:
            raise ValueError("blocks must be positive")
        self.channels = channels
        self.blocks = blocks
        self.use_se = use_se
        self.use_bn = use_bn
        self.conv_policy = conv_policy
        self.wdl_value = wdl_value
        self.in_channels = INPUT_CHANNELS
        self.action_size = ACTION_SIZE
        self.stem = nn.Sequential(
            nn.Conv2d(INPUT_CHANNELS, channels, 3, padding=1, bias=False),
            _make_norm(channels, use_bn, groups=8),
            nn.ReLU(),
        )
        self.tower = nn.Sequential(
            *(ResidualBlock(channels, use_se=use_se, use_bn=use_bn) for _ in range(blocks))
        )
        if conv_policy:
            self.policy_head = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                _make_norm(channels, use_bn, groups=8),
                nn.ReLU(),
                nn.Conv2d(channels, ACTION_PLANES, 1),
            )
        else:
            self.policy_head = nn.Sequential(
                nn.Conv2d(channels, 2, 1, bias=False),
                _make_norm(2, use_bn, groups=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(2 * 8 * 8, ACTION_SIZE),
            )

        if wdl_value:
            self.value_head = nn.Sequential(
                nn.Conv2d(channels, 32, 1, bias=False),
                _make_norm(32, use_bn, groups=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(32 * 8 * 8, channels),
                nn.ReLU(),
                nn.Linear(channels, 3),
            )
        else:
            self.value_head = nn.Sequential(
                nn.Conv2d(channels, 1, 1, bias=False),
                _make_norm(1, use_bn, groups=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(8 * 8, channels),
                nn.ReLU(),
                nn.Linear(channels, 1),
                nn.Tanh(),
            )

    def _trunk_and_policy(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not torch.jit.is_tracing():
            if x.ndim == 3:
                x = x.unsqueeze(0)
            if x.ndim != 4 or x.shape[1] != INPUT_CHANNELS or x.shape[-2:] != (8, 8):
                raise ValueError(f"expected (batch, {INPUT_CHANNELS}, 8, 8), got {tuple(x.shape)}")
        trunk = self.tower(self.stem(x))
        p = self.policy_head(trunk)
        if self.conv_policy:
            p = p.flip(-2).permute(0, 2, 3, 1).reshape(p.shape[0], ACTION_SIZE)
        return trunk, p

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        trunk, policy_logits = self._trunk_and_policy(x)
        v_raw = self.value_head(trunk)
        if self.wdl_value:
            probs = torch.softmax(v_raw.float(), dim=-1)
            return policy_logits, probs[:, 0] - probs[:, 2]
        return policy_logits, v_raw.squeeze(-1)

    def forward_train(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(policy_logits, wdl_logits)`` when ``wdl_value=True``, else ``(policy_logits, scalar_value)``."""
        trunk, policy_logits = self._trunk_and_policy(x)
        v_raw = self.value_head(trunk)
        if self.wdl_value:
            return policy_logits, v_raw
        return policy_logits, v_raw.squeeze(-1)


class TrainForwardWrapper(nn.Module):
    """Wraps ``ChessNetwork.forward_train`` so ``torch.compile`` compiles the training path."""

    def __init__(self, network: ChessNetwork) -> None:
        super().__init__()
        self.network = network

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.network.forward_train(x)


def unwrap_network(network: nn.Module) -> ChessNetwork:
    """Return the underlying ChessNetwork even if wrapped by ``torch.compile`` or ``TrainForwardWrapper``."""
    raw = getattr(network, "_orig_mod", network)
    if isinstance(raw, TrainForwardWrapper):
        raw = raw.network
    raw = getattr(raw, "_orig_mod", raw)
    assert isinstance(raw, ChessNetwork)
    return raw


def prepare_network(
    network: nn.Module,
    device: torch.device,
    channels_last: bool = False,
    compile_model: bool = False,
) -> nn.Module:
    """Apply optional CUDA memory-layout and ``torch.compile`` optimizations."""
    prepared: nn.Module = network
    if device.type == "cuda" and channels_last:
        prepared = prepared.to(memory_format=torch.channels_last)
    if compile_model and hasattr(torch, "compile"):
        try:
            prepared = torch.compile(prepared, dynamic=True)
        except Exception as exc:
            print(f"warning: torch.compile unavailable ({exc}); continuing eager", flush=True)
    return prepared


class BucketedCUDAGraphNetwork(nn.Module):
    """Inference wrapper capturing static CUDA graphs at fixed batch buckets."""

    def __init__(
        self,
        network: nn.Module,
        device: torch.device,
        amp: bool = True,
        amp_dtype: torch.dtype = torch.float16,
        channels_last: bool = False,
        buckets: Sequence[int] = (16, 32, 64, 128, 256, 384, 512),
    ) -> None:
        super().__init__()
        self.network = network
        self.device = device
        self.amp = amp and device.type == "cuda"
        self.amp_dtype = amp_dtype
        self.channels_last = channels_last and device.type == "cuda"
        self.buckets = sorted(set(int(b) for b in buckets if b > 0))
        self._graphs: Dict[int, Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._disabled = device.type != "cuda"

    def _capture_bucket(self, bucket_size: int) -> Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]:
        in_dtype = self.amp_dtype if self.amp else torch.float32
        static_in = torch.zeros((bucket_size, INPUT_CHANNELS, 8, 8), device=self.device, dtype=in_dtype)
        if self.channels_last:
            static_in = static_in.to(memory_format=torch.channels_last)

        self.network.eval()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(stream):
            with torch.inference_mode():
                with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp):
                    for _ in range(3):
                        self.network(static_in)
        torch.cuda.current_stream(device=self.device).wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.inference_mode():
                with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp):
                    static_logits, static_values = self.network(static_in)
        return graph, static_in, static_logits, static_values

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = int(x.shape[0])
        if self._disabled or not self.buckets or batch > self.buckets[-1] or torch.cuda.is_current_stream_capturing():
            with torch.inference_mode():
                with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp):
                    return self.network(x)

        bucket = next(b for b in self.buckets if b >= batch)
        entry = self._graphs.get(bucket)
        if entry is None:
            try:
                entry = self._capture_bucket(bucket)
                self._graphs[bucket] = entry
            except Exception as exc:
                print(f"warning: CUDA graph capture failed ({exc}); falling back to eager", flush=True)
                self._disabled = True
                with torch.inference_mode():
                    with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp):
                        return self.network(x)

        graph, static_in, static_logits, static_values = entry
        target_in = x.to(static_in.dtype)
        if self.channels_last:
            target_in = target_in.to(memory_format=torch.channels_last)
        static_in[:batch].copy_(target_in)
        graph.replay()
        return static_logits[:batch].clone(), static_values[:batch].clone()


class EMAWeights:
    """Exponential moving average shadow copy of ``ChessNetwork`` weights."""

    def __init__(self, source: ChessNetwork, decay: float = 0.99, channels_last: bool = False) -> None:
        self.decay = float(decay)
        device = next(source.parameters()).device
        self.net = ChessNetwork(
            channels=source.channels,
            blocks=source.blocks,
            use_se=source.use_se,
            use_bn=source.use_bn,
            conv_policy=source.conv_policy,
            wdl_value=source.wdl_value,
        ).to(device)
        if device.type == "cuda" and channels_last:
            self.net = self.net.to(memory_format=torch.channels_last)
        self.net.load_state_dict(source.state_dict())
        self.net.eval()
        for param in self.net.parameters():
            param.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, source: ChessNetwork) -> None:
        self.updates += 1
        eff_decay = min(self.decay, 1.0 - 1.0 / (self.updates + 1.0))
        one_minus = 1.0 - eff_decay
        for ema_p, src_p in zip(self.net.parameters(), source.parameters()):
            ema_p.mul_(eff_decay).add_(src_p.detach(), alpha=one_minus)
        for ema_b, src_b in zip(self.net.buffers(), source.buffers()):
            ema_b.copy_(src_b)


def _masked_softmax_row(row: Sequence[float], legal: Sequence[int]) -> List[float]:
    if not legal:
        return []
    if len(legal) == 1:
        return [1.0]
    vals = [row[a] for a in legal]
    max_v = max(vals)
    exps = [math.exp(v - max_v) for v in vals]
    inv_sum = 1.0 / sum(exps)
    return [e * inv_sum for e in exps]


class Node:
    """Compact MCTS node storing priors/counts/values only over legal actions."""

    __slots__ = (
        "state",
        "_legal",
        "_raw_p",
        "_p",
        "_n",
        "_q",
        "_total_n",
        "_value_est",
        "children",
        "_terminal",
    )

    def __init__(self, state: ChessState) -> None:
        self.state = state
        self._legal: List[int] = []
        self._raw_p: Optional[List[float]] = None
        self._p: Optional[List[float]] = None
        self._n: Optional[List[float]] = None
        self._q: Optional[List[float]] = None
        self._total_n: float = 0.0
        self._value_est: float = 0.0
        self.children: Dict[int, "Node"] = {}
        self._terminal: bool = state.terminal

    @property
    def terminal(self) -> bool:
        return self._terminal

    def expanded(self) -> bool:
        return self._p is not None

    def create_edges_compact(self, legal: List[int], priors: List[float]) -> None:
        self._legal = legal
        total = sum(priors)
        if not math.isfinite(total) or total <= 0.0:
            uniform = 1.0 / len(legal) if legal else 0.0
            norm = [uniform] * len(legal)
        else:
            inv = 1.0 / total
            norm = [p * inv for p in priors]
        self._raw_p = norm
        self._p = norm
        self._n = [0.0] * len(legal)
        self._q = [0.0] * len(legal)
        self._total_n = 0.0

    def create_edges(self, priors: torch.Tensor) -> None:
        legal = self.state.legal_actions()
        priors_cpu = priors.detach().float().cpu()
        selected = [float(priors_cpu[a].item()) for a in legal]
        self.create_edges_compact(legal, selected)

    def _scatter_full(self, values: Optional[List[float]]) -> Optional[torch.Tensor]:
        if values is None:
            return None
        out = torch.zeros(ACTION_SIZE, dtype=torch.float32)
        if self._legal:
            out[torch.tensor(self._legal, dtype=torch.long)] = torch.tensor(values, dtype=torch.float32)
        return out

    @property
    def p(self) -> Optional[torch.Tensor]:
        return self._scatter_full(self._p)

    @property
    def n(self) -> Optional[torch.Tensor]:
        return self._scatter_full(self._n)

    @property
    def q(self) -> Optional[torch.Tensor]:
        return self._scatter_full(self._q)

    def visit_probs_compact(self, temperature: float) -> Tuple[List[int], List[float]]:
        legal = self._legal
        if not legal or self._n is None:
            return [], []
        counts = self._n
        total = self._total_n
        if total <= 0.0:
            uniform = 1.0 / len(legal)
            return legal, [uniform] * len(legal)
        if temperature < 1e-3:
            best_i = max(range(len(counts)), key=counts.__getitem__)
            probs = [0.0] * len(legal)
            probs[best_i] = 1.0
            return legal, probs
        inv_t = 1.0 / temperature
        scaled = [c ** inv_t if c > 0.0 else 0.0 for c in counts]
        s_sum = sum(scaled)
        if s_sum <= 0.0:
            uniform = 1.0 / len(legal)
            return legal, [uniform] * len(legal)
        inv_s = 1.0 / s_sum
        return legal, [s * inv_s for s in scaled]


def visit_count_to_prob(
    counts: torch.Tensor, temperature: float, legal_actions: Sequence[int]
) -> torch.Tensor:
    result = torch.zeros_like(counts, dtype=torch.float32)
    if not legal_actions:
        return result
    legal = torch.tensor(list(legal_actions), dtype=torch.long)
    selected = counts[legal].float()
    if float(selected.sum()) <= 0:
        result[legal] = 1.0 / len(legal_actions)
        return result
    if temperature < 1e-3:
        result[legal[int(torch.argmax(selected))]] = 1.0
        return result
    scaled = selected.pow(1.0 / temperature)
    result[legal] = scaled / scaled.sum()
    return result


class MCTS:
    def __init__(
        self,
        network: Optional[nn.Module],
        simulations: int = 128,
        device: Union[str, torch.device] = "cpu",
        exploration_constant: float = 1.5,
        fpu_reduction: float = 0.25,
        amp: bool = True,
        amp_dtype: torch.dtype = torch.float16,
        channels_last: bool = False,
        evaluator: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
        batch_legal_evaluator: Optional[
            Callable[[torch.Tensor, Sequence[List[int]]], Tuple[Sequence[Sequence[float]], Sequence[float]]]
        ] = None,
    ) -> None:
        if simulations < 1:
            raise ValueError("simulations must be positive")
        if network is None and evaluator is None and batch_legal_evaluator is None:
            raise ValueError("either network or an evaluator must be provided")
        self.network = network
        self.simulations = simulations
        self.device = torch.device(device)
        self.exploration_constant = exploration_constant
        self.fpu_reduction = max(0.0, float(fpu_reduction))
        self.amp = amp and self.device.type == "cuda"
        self.amp_dtype = amp_dtype
        self.channels_last = channels_last and self.device.type == "cuda"
        self.evaluator = evaluator
        self.batch_legal_evaluator = batch_legal_evaluator

    def _evaluate_batch(self, nodes: Sequence[Node]) -> List[float]:
        if not nodes:
            return []
        legal_lists = [node.state.legal_actions() for node in nodes]
        if self.batch_legal_evaluator is not None:
            encoded = torch.stack([node.state.encode_half() for node in nodes])
            priors_seq, values_seq = self.batch_legal_evaluator(encoded, legal_lists)
            result: List[float] = []
            for index, node in enumerate(nodes):
                node.create_edges_compact(legal_lists[index], list(priors_seq[index]))
                val = float(values_seq[index])
                node._value_est = val
                result.append(val)
            return result

        encoded = torch.stack([node.state.encode() for node in nodes])
        if self.evaluator is not None:
            logits_cpu, values_cpu = self.evaluator(encoded)
            logits_cpu = logits_cpu.float().cpu()
            values_list = values_cpu.float().cpu().tolist()
        else:
            assert self.network is not None
            if self.device.type == "cuda":
                encoded = encoded.pin_memory().to(self.device, non_blocking=True)
                if self.channels_last:
                    encoded = encoded.to(memory_format=torch.channels_last)
            else:
                encoded = encoded.to(self.device)
            with torch.inference_mode():
                autocast = (
                    torch.autocast("cuda", dtype=self.amp_dtype)
                    if self.amp
                    else torch.autocast("cpu", enabled=False)
                )
                with autocast:
                    logits, value = self.network(encoded)
            logits_cpu = logits.float().cpu()
            values_list = value.float().cpu().tolist()
        logits_rows = logits_cpu.tolist()
        result = []
        for index, node in enumerate(nodes):
            legal = legal_lists[index]
            priors = _masked_softmax_row(logits_rows[index], legal)
            node.create_edges_compact(legal, priors)
            val = float(values_list[index])
            node._value_est = val
            result.append(val)
        return result

    def _evaluate(self, node: Node) -> float:
        if node.terminal:
            return node.state.terminal_value()
        return self._evaluate_batch([node])[0]

    def _select_idx(self, node: Node) -> Tuple[int, int]:
        p = node._p
        n = node._n
        q = node._q
        legal = node._legal
        if p is None or n is None or q is None:
            raise RuntimeError("cannot select from an unexpanded node")
        num_legal = len(legal)
        if num_legal == 1:
            return 0, legal[0]
        total_n = node._total_n
        factor = self.exploration_constant * math.sqrt(total_n + 1.0)
        fpu_val = node._value_est - self.fpu_reduction if total_n > 0.0 else node._value_est
        best_idx = 0
        best_score = -1e18
        for i in range(num_legal):
            ni = n[i]
            qi = q[i] if ni > 0.0 else fpu_val
            score = qi + factor * p[i] / (1.0 + ni)
            if score > best_score:
                best_score = score
                best_idx = i
        return best_idx, legal[best_idx]

    @staticmethod
    def _add_root_noise(root: Node, alpha: float = 0.3, fraction: float = 0.25) -> None:
        if root._raw_p is None or not root._legal:
            return
        noise = torch.distributions.Dirichlet(
            torch.full((len(root._legal),), alpha)
        ).sample().tolist()
        one_minus = 1.0 - fraction
        root._p = [one_minus * rp + fraction * nz for rp, nz in zip(root._raw_p, noise)]

    @staticmethod
    def _clear_root_noise(root: Node) -> None:
        if root._raw_p is not None:
            root._p = root._raw_p

    def search(self, state: ChessState, add_root_noise: bool = False) -> Node:
        return self.search_batch([state], add_root_noise=add_root_noise)[0]

    def search_roots(
        self,
        roots: Sequence[Node],
        add_root_noise: bool = False,
        simulations: Optional[int] = None,
        simulations_per_root: Optional[Sequence[int]] = None,
    ) -> None:
        if simulations_per_root is not None:
            if len(simulations_per_root) != len(roots):
                raise ValueError("simulations_per_root length must match roots")
            expandable_pairs = [
                (root, max(1, int(budget)))
                for root, budget in zip(roots, simulations_per_root)
                if not root.terminal
            ]
        else:
            default_sims = self.simulations if simulations is None else max(1, simulations)
            expandable_pairs = [(root, default_sims) for root in roots if not root.terminal]

        if not expandable_pairs:
            return
        expandable_roots = [root for root, _ in expandable_pairs]
        if self.network is not None:
            self.network.eval()
        unexpanded = [root for root in expandable_roots if not root.expanded()]
        if unexpanded:
            self._evaluate_batch(unexpanded)
        if add_root_noise:
            for root in expandable_roots:
                self._add_root_noise(root)
        else:
            for root in expandable_roots:
                self._clear_root_noise(root)

        max_sims = max(budget for _, budget in expandable_pairs)
        for sim_idx in range(max_sims):
            active_roots = [root for root, budget in expandable_pairs if sim_idx < budget]
            paths: List[List[Tuple[Node, int, int]]] = []
            leaves: List[Node] = []
            for root in active_roots:
                node = root
                path: List[Tuple[Node, int, int]] = []
                while node.expanded() and not node.terminal:
                    idx, action = self._select_idx(node)
                    path.append((node, idx, action))
                    child = node.children.get(action)
                    if child is None:
                        child = Node(node.state.apply(action))
                        node.children[action] = child
                    node = child
                paths.append(path)
                if not node.terminal:
                    leaves.append(node)

            leaf_values = iter(self._evaluate_batch(leaves))
            for path in paths:
                if not path:
                    continue
                last_parent, _, last_action = path[-1]
                last_node = last_parent.children[last_action]
                value = last_node.state.terminal_value() if last_node.terminal else next(leaf_values)
                for parent, idx, _ in reversed(path):
                    value = -value
                    parent_n = parent._n
                    parent_q = parent._q
                    assert parent_n is not None and parent_q is not None
                    new_n = parent_n[idx] + 1.0
                    parent_n[idx] = new_n
                    parent._total_n += 1.0
                    parent_q[idx] += (value - parent_q[idx]) / new_n

    def search_batch(self, states: Sequence[ChessState], add_root_noise: bool = False) -> List[Node]:
        roots = [Node(state) for state in states]
        self.search_roots(roots, add_root_noise=add_root_noise)
        return roots


# Compact replay sample: (obs_fp16, sparse_legal_actions_int16, sparse_probs_fp16, value)
CompactSample = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]


def _pick_action_from_probs(legal: List[int], probs: List[float]) -> int:
    if len(legal) == 1:
        return legal[0]
    p_tensor = torch.tensor(probs, dtype=torch.float32)
    idx = int(torch.multinomial(p_tensor, 1).item())
    return legal[idx]


def self_play_pool(
    network: Optional[nn.Module],
    num_games: int,
    concurrent_games: int,
    simulations: int,
    device: Union[str, torch.device],
    temperature_moves: int = 30,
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
    evaluator: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
    batch_legal_evaluator: Optional[
        Callable[[torch.Tensor, Sequence[List[int]]], Tuple[Sequence[Sequence[float]], Sequence[float]]]
    ] = None,
    on_game_finished: Optional[Callable[[int, List[CompactSample], Optional[chess.Color], str], None]] = None,
) -> List[List[CompactSample]]:
    """Generate ``num_games`` self-play games using a rolling pool of ``concurrent_games``."""
    if num_games < 1:
        return []
    import random as _random

    concurrent_games = max(1, min(concurrent_games, num_games))
    fast_sims = max(8, simulations // 3) if fast_simulations is None else max(1, fast_simulations)
    use_playout_cap = 0.0 < playout_cap_prob < 1.0 and fast_sims < simulations
    search = MCTS(
        network,
        simulations=simulations,
        device=device,
        fpu_reduction=fpu_reduction,
        amp=amp,
        amp_dtype=amp_dtype,
        channels_last=channels_last,
        evaluator=evaluator,
        batch_legal_evaluator=batch_legal_evaluator,
    )

    class _Slot:
        __slots__ = ("game_idx", "root", "ply", "trajectory", "resign_allowed", "low_val_streak")

        def __init__(self, game_idx: int) -> None:
            self.game_idx = game_idx
            self.root = Node(ChessState.initial())
            self.ply = 0
            self.trajectory: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, chess.Color]] = []
            self.resign_allowed = resign_threshold is not None and _random.random() >= resign_disable_prob
            self.low_val_streak = {chess.WHITE: 0, chess.BLACK: 0}

    next_game_idx = 0
    slots: List[_Slot] = []
    for _ in range(concurrent_games):
        slots.append(_Slot(next_game_idx))
        next_game_idx += 1

    completed: List[Optional[List[CompactSample]]] = [None] * num_games

    while slots:
        if use_playout_cap:
            is_full_flags = [_random.random() < playout_cap_prob for _ in slots]
            per_root_sims = [simulations if is_full else fast_sims for is_full in is_full_flags]
            search.search_roots(
                [slot.root for slot in slots],
                add_root_noise=True,
                simulations_per_root=per_root_sims,
            )
        else:
            is_full_flags = [True] * len(slots)
            search.search_roots([slot.root for slot in slots], add_root_noise=True, simulations=simulations)

        next_slots: List[_Slot] = []
        for slot, is_full in zip(slots, is_full_flags):
            root = slot.root
            state = root.state

            # Check value-based resignation using root Q / value estimate
            resigned_winner: Optional[chess.Color] = None
            if slot.resign_allowed and resign_threshold is not None and root._q:
                best_q = max(root._q)
                turn = state.current_player
                if best_q < resign_threshold and root._value_est < resign_threshold:
                    slot.low_val_streak[turn] += 1
                else:
                    slot.low_val_streak[turn] = 0
                if slot.low_val_streak[turn] >= resign_plies:
                    resigned_winner = not turn

            if resigned_winner is not None:
                samples = [
                    (obs, l_idx, l_p, 1.0 if player == resigned_winner else -1.0)
                    for obs, l_idx, l_p, player in slot.trajectory
                ]
                completed[slot.game_idx] = samples
                if on_game_finished is not None:
                    on_game_finished(slot.game_idx, samples, resigned_winner, "resign")
                if next_game_idx < num_games:
                    next_slots.append(_Slot(next_game_idx))
                    next_game_idx += 1
                continue

            tau = temperature if slot.ply < temperature_moves else 0.0
            legal, probs = root.visit_probs_compact(tau)
            action = _pick_action_from_probs(legal, probs)
            if is_full:
                obs_half = state.encode_half()
                legal_t = torch.tensor(legal, dtype=torch.int16)
                probs_t = torch.tensor(probs, dtype=torch.float16)
                slot.trajectory.append((obs_half, legal_t, probs_t, state.current_player))

            child = root.children.get(action) if tree_reuse else None
            if child is not None:
                root.children.clear()
                next_root = child
            else:
                next_root = Node(state.apply(action))
            slot.root = next_root
            slot.ply += 1

            if next_root.terminal or slot.ply >= max_plies:
                final_state = next_root.state
                final_state._check_terminal()
                if final_state._terminal_cached:
                    reason = "win" if final_state._winner_cached is not None else "draw"
                else:
                    reason = "max_plies"
                samples = [
                    (obs, l_idx, l_p, final_state.outcome_for(player))
                    for obs, l_idx, l_p, player in slot.trajectory
                ]
                completed[slot.game_idx] = samples
                if on_game_finished is not None:
                    on_game_finished(slot.game_idx, samples, final_state._winner_cached, reason)
                if next_game_idx < num_games:
                    next_slots.append(_Slot(next_game_idx))
                    next_game_idx += 1
            else:
                next_slots.append(slot)
        slots = next_slots

    return [g for g in completed if g is not None]


def self_play_games(
    network: ChessNetwork,
    num_games: int,
    simulations: int,
    device: Union[str, torch.device],
    temperature_moves: int = 30,
    temperature: float = 1.0,
    max_plies: int = 512,
    amp: bool = True,
) -> List[List[Tuple[torch.Tensor, torch.Tensor, float]]]:
    """Generate several games while batching each neural leaf evaluation."""
    compact_games = self_play_pool(
        network=network,
        num_games=num_games,
        concurrent_games=num_games,
        simulations=simulations,
        device=device,
        temperature_moves=temperature_moves,
        temperature=temperature,
        max_plies=max_plies,
        amp=amp,
    )
    expanded: List[List[Tuple[torch.Tensor, torch.Tensor, float]]] = []
    for game in compact_games:
        out_game: List[Tuple[torch.Tensor, torch.Tensor, float]] = []
        for obs_half, legal_idx, legal_probs, val in game:
            pi = torch.zeros(ACTION_SIZE, dtype=torch.float32)
            pi[legal_idx.long()] = legal_probs.float()
            out_game.append((obs_half.float(), pi, val))
        expanded.append(out_game)
    return expanded


def self_play_game(
    network: ChessNetwork,
    simulations: int,
    device: Union[str, torch.device],
    temperature_moves: int = 30,
    temperature: float = 1.0,
    max_plies: int = 512,
    amp: bool = True,
) -> List[Tuple[torch.Tensor, torch.Tensor, float]]:
    """Play one complete game and return (observation, pi, outcome) samples."""
    return self_play_games(
        network=network,
        num_games=1,
        simulations=simulations,
        device=device,
        temperature_moves=temperature_moves,
        temperature=temperature,
        max_plies=max_plies,
        amp=amp,
    )[0]


__all__ = [
    "ACTION_SIZE",
    "BLACK",
    "BucketedCUDAGraphNetwork",
    "ChessNetwork",
    "ChessState",
    "CompactSample",
    "EMAWeights",
    "HISTORY_LENGTH",
    "INPUT_CHANNELS",
    "MCTS",
    "MoveEncoder",
    "Node",
    "TrainForwardWrapper",
    "WHITE",
    "prepare_network",
    "self_play_game",
    "self_play_games",
    "self_play_pool",
    "unwrap_network",
    "visit_count_to_prob",
]

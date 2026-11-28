"""A small, self-contained AlphaZero implementation for Go.

The implementation is deliberately compact so that each part of the algorithm is
easy to inspect:

* :class:`GoState` contains the rules and board encoding.
* :class:`Network` predicts policy logits and a scalar value.
* :class:`Node` and :class:`MCTS` implement neural-network guided tree search.
* :func:`self_play_game` produces the training examples used by ``train.py``.

The default board is 5x5. This is useful for experimenting on a laptop; use a
larger board after the complete training loop works for you.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F


BLACK = 1
WHITE = -1
EMPTY = 0


class ResidualBlock(nn.Module):
    """The residual block used by the small Go policy/value network."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class Network(nn.Module):
    """Predict policy logits and a value from a Go position.

    The input has five planes from the current player's point of view:

    1. current player's stones,
    2. opponent's stones,
    3. current player's stones in the previous position,
    4. opponent's stones in the previous position,
    5. a constant plane.

    The policy has ``board_size * board_size + 1`` outputs. The last output is
    pass. MCTS masks illegal moves before using these logits as priors.
    """

    in_channels = 5

    def __init__(
        self,
        board_size: int = 5,
        hidden_channels: int = 64,
        num_blocks: int = 4,
    ) -> None:
        super().__init__()
        if board_size < 2:
            raise ValueError("board_size must be at least 2")
        if hidden_channels < 4:
            raise ValueError("hidden_channels must be at least 4")
        if num_blocks < 0:
            raise ValueError("num_blocks cannot be negative")

        self.board_size = board_size
        self.action_size = board_size * board_size + 1
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
        )
        self.tower = nn.Sequential(
            *(ResidualBlock(hidden_channels) for _ in range(num_blocks))
        )

        self.policy_head = nn.Sequential(
            nn.Conv2d(hidden_channels, 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * board_size * board_size, self.action_size),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(board_size * board_size, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"expected input shape (batch, {self.in_channels}, board, board), "
                f"got {tuple(x.shape)}"
            )
        x = self.stem(x)
        x = self.tower(x)
        policy_logits = self.policy_head(x)
        value = self.value_head(x).squeeze(-1)
        return policy_logits, value


Board = Tuple[int, ...]


@dataclass(frozen=True)
class GoState:
    """Immutable Go position from the perspective of ``current_player``.

    This uses simple-ko. It is enough for a compact educational implementation
    and keeps each state hashable and safe to store in an MCTS tree.
    """

    board_size: int
    board: Board
    current_player: int = BLACK
    previous_board: Optional[Board] = None
    consecutive_passes: int = 0
    komi: float = 6.5
    terminal: bool = False
    winner: Optional[int] = None

    def __post_init__(self) -> None:
        expected = self.board_size * self.board_size
        if len(self.board) != expected:
            raise ValueError(f"board must contain {expected} points")
        if self.current_player not in (BLACK, WHITE):
            raise ValueError("current_player must be BLACK (1) or WHITE (-1)")

    @classmethod
    def initial(cls, board_size: int = 5, komi: float = 6.5) -> "GoState":
        return cls(board_size, (EMPTY,) * (board_size * board_size), BLACK, komi=komi)

    @property
    def action_size(self) -> int:
        return self.board_size * self.board_size + 1

    @property
    def pass_action(self) -> int:
        return self.board_size * self.board_size

    def _row_col(self, point: int) -> Tuple[int, int]:
        return divmod(point, self.board_size)

    def _neighbors(self, point: int) -> Iterable[int]:
        row, col = self._row_col(point)
        if row > 0:
            yield point - self.board_size
        if row + 1 < self.board_size:
            yield point + self.board_size
        if col > 0:
            yield point - 1
        if col + 1 < self.board_size:
            yield point + 1

    def _group_and_liberties(
        self, board: Sequence[int], start: int
    ) -> Tuple[set[int], set[int]]:
        color = board[start]
        if color == EMPTY:
            return set(), set()

        group: set[int] = set()
        liberties: set[int] = set()
        pending = [start]
        while pending:
            point = pending.pop()
            if point in group:
                continue
            group.add(point)
            for neighbor in self._neighbors(point):
                if board[neighbor] == EMPTY:
                    liberties.add(neighbor)
                elif board[neighbor] == color and neighbor not in group:
                    pending.append(neighbor)
        return group, liberties

    def _play_stone(self, action: int) -> Board:
        if not 0 <= action < self.pass_action:
            raise ValueError(f"invalid board action: {action}")
        if self.board[action] != EMPTY:
            raise ValueError("the selected point is occupied")

        board = list(self.board)
        board[action] = self.current_player
        opponent = -self.current_player

        captured: set[int] = set()
        for neighbor in self._neighbors(action):
            if board[neighbor] == opponent:
                group, liberties = self._group_and_liberties(board, neighbor)
                if not liberties:
                    captured.update(group)
        for point in captured:
            board[point] = EMPTY

        _, liberties = self._group_and_liberties(board, action)
        if not liberties:
            raise ValueError("suicide is not legal")

        new_board = tuple(board)
        if self.previous_board is not None and new_board == self.previous_board:
            raise ValueError("simple-ko violation")
        return new_board

    def legal_actions(self) -> List[int]:
        if self.terminal:
            return []
        actions = []
        for action, point in enumerate(self.board):
            if point == EMPTY:
                try:
                    self._play_stone(action)
                except ValueError:
                    continue
                actions.append(action)
        actions.append(self.pass_action)
        return actions

    def _score(self, board: Sequence[int]) -> int:
        """Return the winner under area scoring and this state's komi."""
        black_score = sum(point == BLACK for point in board)
        white_score = sum(point == WHITE for point in board)
        visited: set[int] = set()

        for point, value in enumerate(board):
            if value != EMPTY or point in visited:
                continue
            region: set[int] = set()
            bordering_colors: set[int] = set()
            pending = [point]
            while pending:
                current = pending.pop()
                if current in region:
                    continue
                region.add(current)
                visited.add(current)
                for neighbor in self._neighbors(current):
                    if board[neighbor] == EMPTY and neighbor not in region:
                        pending.append(neighbor)
                    elif board[neighbor] != EMPTY:
                        bordering_colors.add(board[neighbor])
            if bordering_colors == {BLACK}:
                black_score += len(region)
            elif bordering_colors == {WHITE}:
                white_score += len(region)

        total_white = white_score + self.komi
        if black_score > total_white:
            return BLACK
        if total_white > black_score:
            return WHITE
        return 0

    def apply(self, action: int) -> "GoState":
        if self.terminal:
            raise ValueError("cannot play after the game has ended")

        if action == self.pass_action:
            next_passes = self.consecutive_passes + 1
            next_board = self.board
        else:
            next_passes = 0
            next_board = self._play_stone(action)

        is_terminal = next_passes >= 2
        winner = self._score(next_board) if is_terminal else None
        return GoState(
            board_size=self.board_size,
            board=next_board,
            current_player=-self.current_player,
            previous_board=self.board,
            consecutive_passes=next_passes,
            komi=self.komi,
            terminal=is_terminal,
            winner=winner,
        )

    def terminal_value(self) -> float:
        if not self.terminal or self.winner is None:
            return 0.0
        if self.winner == 0:
            return 0.0
        return 1.0 if self.winner == self.current_player else -1.0

    def outcome_for(self, player: int) -> float:
        if self.winner is None or self.winner == 0:
            return 0.0
        return 1.0 if self.winner == player else -1.0

    def encode(self) -> torch.Tensor:
        """Encode the position as float32 planes for the neural network."""
        current = torch.tensor(self.board, dtype=torch.float32).view(
            self.board_size, self.board_size
        )
        own = (current == self.current_player).float()
        opponent = (current == -self.current_player).float()

        if self.previous_board is None:
            previous = torch.zeros_like(current)
        else:
            previous = torch.tensor(self.previous_board, dtype=torch.float32).view(
                self.board_size, self.board_size
            )
        previous_own = (previous == self.current_player).float()
        previous_opponent = (previous == -self.current_player).float()
        constant = torch.ones_like(current)
        return torch.stack((own, opponent, previous_own, previous_opponent, constant))


class Node:
    """An MCTS node whose action arrays are indexed by Go action."""

    def __init__(
        self,
        state_data: torch.Tensor,
        player: int,
        game_state: Optional[GoState] = None,
    ) -> None:
        self.state_data = state_data
        self.player = player
        self.game_state = game_state
        self.p: Optional[torch.Tensor] = None
        self.n_i: Optional[torch.Tensor] = None
        self.q: Optional[torch.Tensor] = None
        self.children: Dict[int, "Node"] = {}
        self.terminal = bool(game_state.terminal) if game_state is not None else False
        self._terminal_value = (
            game_state.terminal_value() if game_state is not None else 0.0
        )
        self._legal_actions: Optional[List[int]] = None

    def legal_actions(self) -> List[int]:
        if self.game_state is None:
            return []
        if self._legal_actions is None:
            self._legal_actions = self.game_state.legal_actions()
        return self._legal_actions

    def is_expanded(self) -> bool:
        return self.p is not None

    def create_edges(self, p: torch.Tensor) -> None:
        p = p.detach().float().cpu()
        if p.ndim != 1:
            raise ValueError("priors must be a one-dimensional tensor")
        total = p.sum()
        if not torch.isfinite(total) or total <= 0:
            p = torch.ones_like(p) / p.numel()
        else:
            p = p / total
        self.p = p
        self.n_i = torch.zeros_like(p)
        self.q = torch.zeros_like(p)

    def get_terminal_val(self) -> float:
        return self._terminal_value


def _node_state(node_or_state: Union[Node, GoState]) -> GoState:
    if isinstance(node_or_state, Node):
        if node_or_state.game_state is None:
            raise ValueError("this node does not contain a GoState")
        return node_or_state.game_state
    return node_or_state


def env(state: Union[Node, GoState], a_t: int) -> Union[Node, GoState]:
    """Apply a move, retaining compatibility with the original ``env`` API."""
    game_state = _node_state(state)
    next_state = game_state.apply(a_t)
    if isinstance(state, Node):
        return Node(next_state.encode(), next_state.current_player, next_state)
    return next_state


c_puct = 1.5
N_sim = 100


def puct_select(state: Node, exploration_constant: float = c_puct) -> int:
    if not state.is_expanded() or state.p is None or state.n_i is None or state.q is None:
        raise ValueError("PUCT selection requires an expanded node")
    n_s = torch.sum(state.n_i)
    exploration = (
        exploration_constant
        * state.p
        * torch.sqrt(n_s + 1.0)
        / (1.0 + state.n_i)
    )
    scores = state.q + exploration
    if state.game_state is not None:
        legal_mask = torch.full_like(scores, float("-inf"))
        legal_mask[state.legal_actions()] = 0.0
        scores = scores + legal_mask
    return int(torch.argmax(scores).item())


def visit_count_to_prob(
    n_i: torch.Tensor, temp: float = 1.0, legal_actions: Optional[Sequence[int]] = None
) -> torch.Tensor:
    """Convert root visit counts into the policy target ``pi``."""
    counts = n_i.detach().float().clone()
    if legal_actions is not None:
        mask = torch.zeros_like(counts)
        mask[list(legal_actions)] = 1.0
        counts *= mask

    if counts.sum() <= 0:
        if legal_actions is None:
            return torch.ones_like(counts) / counts.numel()
        result = torch.zeros_like(counts)
        result[list(legal_actions)] = 1.0 / len(legal_actions)
        return result

    if temp < 1e-3:
        result = torch.zeros_like(counts)
        result[int(torch.argmax(counts).item())] = 1.0
        return result

    scaled = torch.pow(counts, 1.0 / temp)
    return scaled / scaled.sum()


class MCTS:
    """Neural-network guided Monte-Carlo tree search."""

    def __init__(
        self,
        network: Network,
        simulations: int = N_sim,
        device: Union[str, torch.device] = "cpu",
        exploration_constant: float = c_puct,
    ) -> None:
        if simulations < 1:
            raise ValueError("simulations must be positive")
        self.network = network
        self.simulations = simulations
        self.device = torch.device(device)
        self.exploration_constant = exploration_constant

    def _evaluate(self, node: Node) -> float:
        if node.terminal:
            return node.get_terminal_val()
        with torch.no_grad():
            logits, value = self.network(node.state_data.to(self.device).unsqueeze(0))
        logits = logits.squeeze(0).detach().cpu()
        value_float = float(value.squeeze().item())

        legal = node.legal_actions()
        legal_mask = torch.full_like(logits, float("-inf"))
        legal_mask[legal] = 0.0
        priors = torch.softmax(logits + legal_mask, dim=0)
        node.create_edges(priors)
        return value_float

    def _add_root_noise(
        self, root: Node, alpha: float = 0.3, exploration_fraction: float = 0.25
    ) -> None:
        if not root.is_expanded() or root.p is None or root.game_state is None:
            return
        legal = root.legal_actions()
        noise = torch.zeros_like(root.p)
        noise_values = torch.distributions.Dirichlet(
            torch.full((len(legal),), alpha, dtype=torch.float32)
        ).sample()
        noise[legal] = noise_values
        root.p = (1.0 - exploration_fraction) * root.p + exploration_fraction * noise
        root.p /= root.p.sum()

    def search(
        self,
        root_state: GoState,
        add_root_noise: bool = False,
        dirichlet_alpha: float = 0.3,
    ) -> Node:
        root = Node(root_state.encode(), root_state.current_player, root_state)
        self.network.eval()
        if root.terminal:
            return root
        self._evaluate(root)
        if add_root_noise:
            self._add_root_noise(root, alpha=dirichlet_alpha)

        for _ in range(self.simulations):
            node = root
            search_path: List[Tuple[Node, int]] = []

            while node.is_expanded() and not node.terminal:
                action = puct_select(node, self.exploration_constant)
                search_path.append((node, action))
                if action not in node.children:
                    node.children[action] = env(node, action)  # type: ignore[assignment]
                node = node.children[action]

            value = self._evaluate(node) if not node.terminal else node.get_terminal_val()
            for parent, action in reversed(search_path):
                value = -value
                assert parent.n_i is not None and parent.q is not None
                parent.n_i[action] += 1.0
                parent.q[action] += (value - parent.q[action]) / parent.n_i[action]
        return root


def self_play_game(
    network: Network,
    board_size: int = 5,
    simulations: int = N_sim,
    temperature_moves: int = 12,
    temperature: float = 1.0,
    device: Union[str, torch.device] = "cpu",
    komi: float = 6.5,
    max_moves: Optional[int] = None,
) -> List[Tuple[torch.Tensor, torch.Tensor, float]]:
    """Generate one self-play game as ``(encoded_state, pi, z)`` examples."""
    searcher = MCTS(network, simulations=simulations, device=device)
    state = GoState.initial(board_size=board_size, komi=komi)
    history: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
    move_number = 0
    move_limit = max_moves or (board_size * board_size * 2 + 2)

    while not state.terminal and move_number < move_limit:
        root = searcher.search(state, add_root_noise=True)
        legal = state.legal_actions()
        assert root.n_i is not None
        move_temperature = temperature if move_number < temperature_moves else 0.0
        pi = visit_count_to_prob(root.n_i, move_temperature, legal)
        action = int(torch.multinomial(pi, 1).item())
        history.append((state.encode(), pi, state.current_player))
        state = state.apply(action)
        move_number += 1

    # The move limit is a safety valve for very large boards. Finish the game
    # normally if it was reached before two passes.
    while not state.terminal:
        state = state.apply(state.pass_action)

    return [(encoded, pi, state.outcome_for(player)) for encoded, pi, player in history]


__all__ = [
    "BLACK",
    "WHITE",
    "GoState",
    "MCTS",
    "Network",
    "Node",
    "env",
    "puct_select",
    "self_play_game",
    "visit_count_to_prob",
]

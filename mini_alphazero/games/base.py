"""The contract: values always refer to the player whose turn it is."""

from dataclasses import dataclass
from typing import Protocol
import numpy as np


@dataclass(frozen=True)
class State:
    board: tuple[int, ...]
    to_play: int = 1

    def __post_init__(self):
        if not isinstance(self.board, tuple):
            object.__setattr__(self, "board", tuple(self.board))


class Game(Protocol):
    name: str
    size: int
    action_size: int

    def initial_state(self) -> State: ...
    def legal_actions(self, state: State) -> tuple[int, ...]: ...
    def next_state(self, state: State, action: int) -> State: ...
    def terminal_value(self, state: State) -> float | None: ...


def encode(game: Game, state: State) -> np.ndarray:
    """Two occupancy planes: current player's pieces, opponent's pieces."""
    board = np.asarray(state.board).reshape(game.size, game.size)
    return np.stack((board == state.to_play, board == -state.to_play)).astype(np.float32)


def make_game(name: str) -> Game:
    # These imports stay local so the state contract has no circular imports.
    from .tictactoe import TicTacToe
    from .othello import Othello
    if name == "tictactoe":
        return TicTacToe()
    if name in ("othello6", "othello8"):
        return Othello(int(name[-1]))
    raise ValueError(f"Unknown game: {name}; use tictactoe, othello6 or othello8")

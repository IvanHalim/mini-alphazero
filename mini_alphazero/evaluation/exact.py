"""Independent Tic-Tac-Toe oracle. Only the final board adapter uses Game's State.

Bits 0..8 are row-major squares. The recursion alternates the two masks, stops
at the first winning line, and solves every distinct reachable position once.
No production move generator, terminal check, minimax agent or network is used.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from ..games.base import State


@lru_cache(maxsize=5478)
def orbit_key(state):
    """Smallest ternary board code over rotations and reflections (absolute colors)."""
    board = np.asarray(state.board).reshape(3, 3)
    powers = 3 ** np.arange(9)
    return min(int((view.ravel() + 1) @ powers)
               for k in range(4) for rotated in (np.rot90(board, k),)
               for view in (rotated, np.fliplr(rotated)))


@dataclass(frozen=True)
class SolvedPosition:
    state: State
    key: int
    ply: int
    tactic: str
    action_values: tuple  # None for occupied squares, else outcome for the mover

    @property
    def value(self):
        return max(v for v in self.action_values if v is not None)

    @property
    def optimal_actions(self):
        best = self.value
        return tuple(a for a, v in enumerate(self.action_values) if v == best)


def has_line(mask):
    lines = (0b000000111, 0b000111000, 0b111000000,
             0b001001001, 0b010010010, 0b100100100,
             0b100010001, 0b001010100)
    return any(mask & line == line for line in lines)


@lru_cache(maxsize=1)
def solved_positions():
    positions = []

    @lru_cache(maxsize=None)
    def solve(ours, theirs):
        if has_line(theirs):
            return -1
        occupied = ours | theirs
        if occupied == 511:
            return 0
        free = [a for a in range(9) if not occupied & (1 << a)]
        values = [None] * 9
        for a in free:
            values[a] = -solve(theirs, ours | (1 << a))
        ply = occupied.bit_count()
        player = 1 if ply % 2 == 0 else -1
        board = tuple(player * (int(bool(ours & (1 << a))) - int(bool(theirs & (1 << a))))
                      for a in range(9))
        if any(has_line(ours | (1 << a)) for a in free):
            tactic = "win_in_one"
        elif any(has_line(theirs | (1 << a)) for a in free):
            tactic = "opponent_win_in_one"
        else:
            tactic = "no_immediate_threat"
        position = SolvedPosition(State(board, player), (ours << 9) | theirs,
                                  ply, tactic, tuple(values))
        positions.append(position)
        return position.value

    solve(0, 0)
    return tuple(sorted(positions, key=lambda p: (p.ply, p.key)))

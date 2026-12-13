from functools import lru_cache
from .base import State


class Othello:
    """Standard flipping/pass rules on a 6x6 or 8x8 board; black (+1) starts."""
    directions = ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1))

    def __init__(self, size=6, placement_cache_size=4096):
        if size not in (6, 8):
            raise ValueError("Othello size must be 6 or 8")
        if not isinstance(placement_cache_size, int) or placement_cache_size < 0:
            raise ValueError("placement_cache_size must be a nonnegative integer")
        self.size = size
        self.name = f"othello{size}"
        self.pass_action = size * size
        self.action_size = self.pass_action + 1
        # Within one board size, State(board, to_play) determines every capture.
        # Switching sides on a pass produces a different key. Zero keeps the
        # uncached directional rule available for comparison.
        if placement_cache_size:
            self.placements = lru_cache(maxsize=placement_cache_size)(self.placements)

    def initial_state(self):
        n, m = self.size, self.size // 2
        board = [0] * (n * n)
        for row, col, piece in ((m-1,m-1,-1),(m,m,-1),(m-1,m,1),(m,m-1,1)):
            board[row*n+col] = piece
        return State(tuple(board))

    def flips(self, state, action):
        n = self.size
        if not 0 <= action < n*n or state.board[action]:
            return ()
        row, col = divmod(action, n)
        captured = []
        for dr, dc in self.directions:
            r, c = row+dr, col+dc
            ray = []
            while 0 <= r < n and 0 <= c < n and state.board[r*n+c] == -state.to_play:
                ray.append(r*n+c)
                r, c = r+dr, c+dc
            if ray and 0 <= r < n and 0 <= c < n and state.board[r*n+c] == state.to_play:
                captured.extend(ray)
        return tuple(captured)

    def placements(self, state):
        return tuple(a for a, piece in enumerate(state.board) if not piece and self.flips(state, a))

    def terminal_value(self, state):
        if self.placements(state) or self.placements(State(state.board, -state.to_play)):
            return None
        margin = sum(state.board) * state.to_play
        return float((margin > 0) - (margin < 0))

    def legal_actions(self, state):
        placements = self.placements(state)
        if placements:
            return placements
        if self.placements(State(state.board, -state.to_play)):
            return (self.pass_action,)
        return ()

    def next_state(self, state, action):
        board = list(state.board)
        if action == self.pass_action:
            if self.legal_actions(state) != (self.pass_action,):
                raise ValueError("Pass is legal only when the opponent can move and you cannot")
        else:
            captured = self.flips(state, action)
            if not captured:
                raise ValueError(f"Illegal move: {action}")
            for square in (action,) + captured:
                board[square] = state.to_play
        return State(tuple(board), -state.to_play)

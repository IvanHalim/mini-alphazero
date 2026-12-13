from functools import lru_cache
import numpy as np
from ..games.base import State


class RandomAgent:
    def __init__(self, game, seed=0):
        self.game, self.rng = game, np.random.default_rng(seed)

    def choose(self, state):
        return int(self.rng.choice(self.game.legal_actions(state)))


@lru_cache(maxsize=10000)
def exact_value(game, state):
    """Fixed rules determine the score. Agents with different tie seeds can share it."""
    value = game.terminal_value(state)
    if value is not None:
        return value
    return max(-exact_value(game, game.next_state(state, a)) for a in game.legal_actions(state))


class MinimaxAgent:
    """Exact Tic-Tac-Toe; depth-limited alpha-beta with a heuristic for Othello."""
    def __init__(self, game, depth=3, seed=0):
        if depth < 1:
            raise ValueError("depth must be positive")
        self.game, self.depth = game, depth
        self.rng = np.random.default_rng(seed)

    def exact(self, state):
        return exact_value(self.game, state)

    def heuristic(self, state):
        n = self.game.size
        corners = (0, n-1, n*(n-1), n*n-1)
        corner_score = sum(state.board[a] * state.to_play for a in corners) / 4
        ours = len(self.game.placements(state))
        theirs = len(self.game.placements(State(state.board, -state.to_play)))
        mobility = (ours-theirs) / max(1, ours+theirs)
        discs = sum(state.board)*state.to_play / (n*n)
        return 0.5*corner_score + 0.3*mobility + 0.1*discs

    def negamax(self, state, depth, alpha=-2.0, beta=2.0):
        value = self.game.terminal_value(state)
        if value is not None:
            return value
        legal = self.game.legal_actions(state)
        if len(legal) == 1 and legal[0] == getattr(self.game, "pass_action", -1):
            return -self.negamax(self.game.next_state(state, legal[0]), depth, -beta, -alpha)
        if depth == 0:
            return self.heuristic(state)
        best = -2.0
        for action in legal:
            best = max(best, -self.negamax(self.game.next_state(state, action), depth-1, -beta, -alpha))
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best

    def choose(self, state):
        legal = self.game.legal_actions(state)
        if not legal:
            raise ValueError("Game is finished")
        if self.game.name == "tictactoe":
            scores = [-self.exact(self.game.next_state(state, a)) for a in legal]
        else:
            scores = [-self.negamax(self.game.next_state(state, a), self.depth-1) for a in legal]
        best = np.flatnonzero(np.asarray(scores) == max(scores))
        return legal[int(self.rng.choice(best))]

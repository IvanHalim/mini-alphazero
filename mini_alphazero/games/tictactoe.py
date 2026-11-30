from .base import State


class TicTacToe:
    name = "tictactoe"
    size = 3
    action_size = 9
    lines = ((0,1,2), (3,4,5), (6,7,8), (0,3,6), (1,4,7), (2,5,8), (0,4,8), (2,4,6))

    def initial_state(self):
        return State((0,) * 9)

    def terminal_value(self, state):
        for a, b, c in self.lines:
            if state.board[a] and state.board[a] == state.board[b] == state.board[c]:
                return float(state.board[a] * state.to_play)
        return 0.0 if 0 not in state.board else None

    def legal_actions(self, state):
        if self.terminal_value(state) is not None:
            return ()
        return tuple(i for i, piece in enumerate(state.board) if piece == 0)

    def next_state(self, state, action):
        if action not in self.legal_actions(state):
            raise ValueError(f"Illegal move: {action}")
        board = list(state.board)
        board[action] = state.to_play
        return State(tuple(board), -state.to_play)

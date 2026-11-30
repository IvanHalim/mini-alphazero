import numpy as np
import pytest
from mini_alphazero.games import State, TicTacToe, Othello, encode


def test_tictactoe_full_reachable_state_graph():
    game = TicTacToe()
    seen, stack = set(), [game.initial_state()]
    while stack:
        state = stack.pop()
        if state in seen:
            continue
        seen.add(state)
        board = np.asarray(state.board).reshape(3,3)
        lines = list(board) + list(board.T) + [board.diagonal(), np.fliplr(board).diagonal()]
        winner = next((int(line[0]) for line in lines if abs(sum(line)) == 3), 0)
        expected = winner*state.to_play if winner else (0.0 if not (board==0).any() else None)
        assert game.terminal_value(state) == expected
        legal = game.legal_actions(state)
        if expected is not None:
            assert legal == ()
        else:
            assert legal == tuple(np.flatnonzero(board.reshape(-1)==0))
            for action in legal:
                child = game.next_state(state, action)
                assert child.to_play == -state.to_play
                assert sum(a!=b for a,b in zip(child.board,state.board)) == 1
                stack.append(child)
    assert len(seen) == 5478


@pytest.mark.parametrize("size", [6,8])
def test_othello_opening_flips_and_immutability(size):
    game = Othello(size)
    state = game.initial_state()
    assert len(game.legal_actions(state)) == 4
    action = game.legal_actions(state)[0]
    child = game.next_state(state, action)
    assert child.board.count(1) == 4 and child.board.count(-1) == 1
    assert state.board.count(1) == 2 and state.board.count(-1) == 2
    with pytest.raises(ValueError):
        game.next_state(state,game.pass_action)
    with pytest.raises(ValueError):
        game.next_state(state,0)


@pytest.mark.parametrize("size", [6,8])
def test_othello_forced_pass_and_terminal_perspectives(size):
    game = Othello(size)
    state = State((0,-1)+(1,)*(size*size-2),-1)
    assert game.terminal_value(state) is None
    assert game.legal_actions(state) == (game.pass_action,)
    passed = game.next_state(state,game.pass_action)
    assert passed.board == state.board and passed.to_play == 1
    finished = game.next_state(passed,0)
    assert game.terminal_value(finished) == -1
    assert game.terminal_value(State(finished.board,1)) == 1
    assert game.legal_actions(finished) == ()


def test_othello_ends_when_neither_player_can_move_with_empty_squares():
    game=Othello(6)
    state=State((1,)*35+(0,),-1)
    assert game.terminal_value(state) == -1
    assert game.legal_actions(state) == ()
    with pytest.raises(ValueError): game.next_state(state,36)


def test_othello_draw_and_no_edge_wrap():
    game=Othello(6)
    assert game.terminal_value(State((1,)*18+(-1,)*18)) == 0
    board=[0]*36
    board[5],board[6]=1,-1
    assert game.flips(State(tuple(board)),7) == ()


@pytest.mark.parametrize("size", [6,8])
def test_othello_random_games_conserve_and_flip_correctly(size):
    game, rng = Othello(size), np.random.default_rng(17)
    for _ in range(8):
        state = game.initial_state()
        moves=0
        while game.terminal_value(state) is None:
            action=int(rng.choice(game.legal_actions(state)))
            captured=game.flips(state,action)
            child=game.next_state(state,action)
            if action != game.pass_action:
                assert child.board.count(0) == state.board.count(0)-1
                assert all(child.board[a]==state.to_play for a in captured)
                assert sum(child.board)-sum(state.board)==state.to_play*(1+2*len(captured))
            state=child; moves+=1
            assert moves <= 2*size*size


def test_encoding_is_relative_to_current_player():
    game=TicTacToe(); state=State((1,-1)+(0,)*7,-1)
    x=encode(game,state)
    assert x.shape == (2,3,3) and x.dtype==np.float32
    assert x[0,0,1]==1 and x[1,0,0]==1
    np.testing.assert_array_equal(encode(game,State(state.board,1)),x[::-1])

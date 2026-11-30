import numpy as np
import pytest
from mini_alphazero.games import State, TicTacToe, Othello
from mini_alphazero.agents import MCTS, RolloutEvaluator, MinimaxAgent
from mini_alphazero.agents.mcts import visit_policy


def uniform_evaluator(game):
    return lambda state: (np.ones(game.action_size)/game.action_size,0.0)


@pytest.mark.parametrize("player", [1,-1])
@pytest.mark.parametrize("mode", ["uct","puct"])
def test_search_takes_a_win_and_backups_have_correct_sign(player,mode):
    game=TicTacToe(); state=State(tuple(player*x for x in (1,1,0,-1,-1,0,0,0,0)),player)
    rng=np.random.default_rng(13)
    evaluator=RolloutEvaluator(game,rng) if mode=="uct" else uniform_evaluator(game)
    result=MCTS(game,evaluator,128,mode=mode,rng=rng).search(state)
    assert result.policy.argmax()==2
    assert result.q_values[2]==1
    assert result.visits.sum()==128
    assert result.policy.sum()==1
    assert result.policy[0]==0 and result.visits[0]==0


def test_forced_pass_backup():
    game=Othello(6); state=State((0,-1)+(1,)*34,-1)
    result=MCTS(game,uniform_evaluator(game),64).search(state)
    assert result.policy[36]==1 and result.visits[36]==64
    assert result.root_value < -0.95 and result.q_values[36] < -0.95


def test_terminal_search_is_rejected_without_calling_evaluator():
    def bad(_): raise AssertionError("Evaluator must not be called")
    with pytest.raises(ValueError):
        MCTS(TicTacToe(),bad).search(State((1,1,1,-1,-1,0,0,0,0),-1))


def test_seeded_noise_and_temperature_are_legal_and_repeatable():
    game=TicTacToe(); state=game.next_state(game.initial_state(),4)
    results=[MCTS(game,uniform_evaluator(game),32,seed=55).search(state,1,0.25,0.3) for _ in range(2)]
    np.testing.assert_array_equal(results[0].visits,results[1].visits)
    assert results[0].priors[4]==0
    assert np.isclose(results[0].priors.sum(),1)
    assert np.isclose(results[0].policy.sum(),1)
    assert np.isfinite(visit_policy(np.array([0,1,8]),(0,1,2),1e-9,np.random.default_rng(0))).all()


def test_perfect_tictactoe_opening_value():
    game=TicTacToe()
    assert MinimaxAgent(game).exact(game.initial_state())==0


@pytest.mark.parametrize("simulations",[0,-1,1.5])
def test_bad_simulation_budget(simulations):
    with pytest.raises(ValueError): MCTS(TicTacToe(),None,simulations)

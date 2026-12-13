from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
import torch

from mini_alphazero.agents import MCTS
from mini_alphazero.agents.mcts import Node, visit_policy
from mini_alphazero.games import Othello, State, TicTacToe
from mini_alphazero.factory import make_agent
from mini_alphazero.evaluation import arena
from mini_alphazero.models import NeuralEvaluator, PolicyValueNet
from mini_alphazero.training import Example, TrainConfig, augment_example, self_play
from mini_alphazero.training.trainer import training_step


def test_tiny_temperature_and_overflowing_legal_prior_weights():
    rng = np.random.default_rng(4)
    counts = np.array([80, 2, 8, 8, 0])
    pi = visit_policy(counts, (1, 2, 3, 4), np.nextafter(0., 1.), rng)
    np.testing.assert_array_equal(pi, [0, 0, .5, .5, 0])
    game = TicTacToe()
    state = game.next_state(game.initial_state(), 4)
    for weights in [np.full(9, 1.e308), np.zeros(9)]:
        result = MCTS(game, lambda _: (weights, 0.), simulations=2).search(state)
        np.testing.assert_array_equal(result.priors, [1/8] * 4 + [0] + [1/8] * 4)


def test_puct_compares_from_parent_and_noise_does_not_mutate_cached_priors():
    game = TicTacToe()
    state = game.initial_state()
    model = PolicyValueNet(3, 9)
    evaluator = NeuralEvaluator(game, model)
    root = Node(state, visits=9)
    a = Node(game.next_state(state, 0), prior=.75, visits=6, value_sum=1.5)
    b = Node(game.next_state(state, 1), prior=.25, visits=3, value_sum=-1.5)
    root.children = {0: a, 1: b}
    searcher = MCTS(game, evaluator, 8)
    assert searcher.select(root) is b
    prior, _ = evaluator(state)
    with pytest.raises(ValueError):
        prior[0] = 1
    noisy = searcher.search(state, noise_fraction=.4)
    assert not np.allclose(noisy.priors, prior)
    np.testing.assert_allclose(searcher.search(state).priors, prior)
    with torch.no_grad():
        model.policy_head.bias[0] += 5
    evaluator.clear()
    assert evaluator(state)[0][0] > prior[0]


@pytest.mark.parametrize(("moves", "winner"), [([0,3,1,4,2], 1), ([0,3,1,4,8,5], -1),
                                                ([0,1,2,4,3,5,7,6,8], 0)])
def test_finished_game_assigns_actual_outcome_to_every_replay_row(moves, winner):
    class PrescribedGame(TicTacToe):
        def legal_actions(self, state):
            return (moves[9 - state.board.count(0)],) if self.terminal_value(state) is None else ()

    game = PrescribedGame()
    config = replace(TrainConfig(), simulations=3, temperature_moves=0)
    examples = self_play(game, lambda _: (np.ones(9), .37), config, np.random.default_rng(8))
    assert len(examples) == len(moves)
    for e, action in zip(examples, moves):
        assert e.value == winner * e.state.to_play
        assert e.policy[action] == 1 and sum(e.policy) == 1


def test_replay_owns_arrays_and_augmented_batches():
    board, policy = [0] * 9, np.full(9, 1/9)
    e = Example(State(board), policy, 0.)
    board[0], policy[0] = 1, 0
    x, pi, _ = augment_example(TicTacToe(), e, 0)
    x.fill(7)
    pi.fill(0)
    assert e.state.board == (0,) * 9 and e.policy == (1/9,) * 9
    with pytest.raises(FrozenInstanceError):
        e.value = 1.


def test_cooling_the_move_keeps_the_soft_search_target():
    game = TicTacToe()
    config = replace(TrainConfig(), simulations=24, temperature_moves=0)
    rows = self_play(game, lambda _: (np.ones(9), 0.), config, np.random.default_rng(23))
    assert np.count_nonzero(rows[0].policy) > 1
    for previous, current in zip(rows, rows[1:]):
        action, = [i for i in range(9) if previous.state.board[i] != current.state.board[i]]
        assert previous.policy[action] == max(previous.policy)


@pytest.mark.parametrize("symmetry", range(8))
def test_othello_symmetry_preserves_full_action_distribution_and_successors(symmetry):
    game = Othello(6)
    s = game.initial_state()
    for _ in range(5):
        s = game.next_state(s, game.legal_actions(s)[0])
    legal = game.legal_actions(s)
    weights = np.zeros(37)
    weights[list(legal)] = np.arange(1, len(legal) + 1)
    weights /= weights.sum()
    x, pi, _ = augment_example(game, Example(s, weights, -.5), symmetry)
    transformed = State(tuple((s.to_play * (x[0] - x[1])).astype(int).ravel()), s.to_play)
    assert set(np.flatnonzero(pi)) == set(game.legal_actions(transformed))
    for action in legal:
        mapped, = np.flatnonzero(np.isclose(pi, weights[action]))
        child = game.next_state(s, action)
        child_x, _, _ = augment_example(game, Example(child, weights, .5), symmetry)
        expected = tuple((child.to_play * (child_x[0] - child_x[1])).astype(int).ravel())
        assert game.next_state(transformed, int(mapped)).board == expected


def test_known_policy_value_losses_and_gradients():
    game, model = TicTacToe(), PolicyValueNet(3, 9)
    for param in model.parameters():
        torch.nn.init.zeros_(param)
    pi = (0., .25, .75) + (0.,) * 6
    example = Example(game.initial_state(), pi, -1.)
    config = replace(TrainConfig(), augment=False, batch_size=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.)
    p, v = training_step(model, optimizer, game, [example], config, np.random.default_rng(3))
    assert p == pytest.approx(np.log(9)) and v == 1.
    np.testing.assert_allclose(model.policy_head.bias.grad, 1/9 - np.array(pi), atol=1e-7)
    assert model.value_head.bias.grad.item() == 2.


def test_nonfinite_gradient_stops_before_optimizer_update():
    model = PolicyValueNet(3, 9)
    game = TicTacToe()
    before = [p.detach().clone() for p in model.parameters()]
    model.value_head.bias.register_hook(lambda g: torch.full_like(g, float("nan")))
    example = Example(game.initial_state(), (1/9,) * 9, 1.)
    with pytest.raises(RuntimeError, match="non-finite"):
        training_step(model, torch.optim.Adam(model.parameters()), game, [example],
                      replace(TrainConfig(), batch_size=1), np.random.default_rng(9))
    for previous, current in zip(before, model.parameters()):
        torch.testing.assert_close(previous, current)


@pytest.mark.parametrize("size", [6, 8])
def test_cached_and_reference_othello_agree_through_games_and_pass(size):
    game, reference = Othello(size), Othello(size, placement_cache_size=0)
    rng = np.random.default_rng(15)
    for start in [game.initial_state(), State((0, -1) + (1,) * (size * size - 2), -1)]:
        state = start
        while game.terminal_value(state) is None:
            assert reference.terminal_value(state) is None
            legal = game.legal_actions(state)
            assert legal == reference.legal_actions(state)
            a = int(rng.choice(legal))
            assert game.next_state(state, a) == reference.next_state(state, a)
            state = game.next_state(state, a)
        assert game.terminal_value(state) == reference.terminal_value(state)


def test_paired_openings_are_replayed_in_both_seats_and_count_pairs_for_uncertainty():
    game = TicTacToe()
    starts = []

    def factory(seed):
        agent = make_agent(game, "random", seed)
        choose = agent.choose
        def record(state):
            if state.board.count(0) == 7:
                starts.append(state)
            return choose(state)
        agent.choose = record
        return agent

    report = arena(game, factory, factory, games=12, seed=100, opening_plies=2, opening_seed=77)
    assert starts[::2] == starts[1::2] and len(set(starts)) > 1
    pairs = report["opening_pairs"]
    assert len(pairs) == 6
    assert all(len(pair["moves"]) == 2 for pair in pairs)
    assert sum(pair["first"] + pair["second"] for pair in pairs) == report["wins"] - report["losses"]
    radius = np.sqrt(np.log(40) / (2 * len(pairs)))
    np.testing.assert_allclose(report["score_95pct_hoeffding"],
                               np.clip([report["score"] - radius, report["score"] + radius], 0, 1))

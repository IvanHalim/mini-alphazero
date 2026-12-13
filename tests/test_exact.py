from collections import Counter

from mini_alphazero.agents import MinimaxAgent
from mini_alphazero.evaluation.diagnostics import PositionTotals
from mini_alphazero.evaluation.exact import solved_positions
from mini_alphazero.games import TicTacToe


def test_independent_oracle_matches_every_legal_transition():
    game = TicTacToe()
    agent = MinimaxAgent(game)
    positions = solved_positions()
    assert len({p.key for p in positions}) == len({p.state for p in positions}) == 4520
    assert Counter(p.value for p in positions) == {1: 2836, 0: 1052, -1: 632}
    assert [sum(p.ply == i for p in positions) for i in range(9)] == [1, 9, 72, 252, 756, 1140, 1372, 696, 222]
    assert positions[0].optimal_actions == tuple(range(9))
    for p in positions:
        legal = game.legal_actions(p.state)
        assert tuple(a for a, v in enumerate(p.action_values) if v is not None) == legal
        assert agent.exact(p.state) == p.value
        assert all(p.action_values[a] == -agent.exact(game.next_state(p.state, a)) for a in legal)


def test_diagnostic_denominators_and_avoidable_errors():
    totals = PositionTotals()
    for value, chosen, meaningful in [(1, 0, True), (1, -1, True), (0, -1, True),
                                      (-1, -1, False), (0, 0, True), (1, 1, False)]:
        totals.add(value, chosen, meaningful, value, 0., .5)
    r = totals.metrics(True, True)
    assert (r["optimal_fraction"], r["optimal_fraction_when_choice_matters"]) == (.5, .25)
    assert r["win_to_draw"] == r["win_to_loss"] == r["draw_to_loss"] == r["unavoidable_losses"] == 1
    assert r["network_value"]["mae"] == 0 and r["search_value"]["mae"] == 4/6

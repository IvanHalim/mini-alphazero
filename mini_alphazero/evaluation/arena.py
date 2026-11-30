import math
import numpy as np


def play_match(game, first, second):
    state, moves = game.initial_state(), []
    while (value := game.terminal_value(state)) is None:
        agent = first if state.to_play == 1 else second
        action = agent.choose(state)
        if action not in game.legal_actions(state):
            raise ValueError(f"Agent chose illegal action {action}")
        moves.append(action)
        state = game.next_state(state, action)
    return int(value * state.to_play), moves


def arena(game, candidate_factory, opponent_factory, games=40, seed=1000):
    """Alternate seats. No training data or root noise belongs in these agents."""
    if games < 2 or games % 2:
        raise ValueError("Use an even number of games >= 2 for balanced seats")
    wins = draws = losses = 0
    seats = {"first": {"wins": 0, "draws": 0, "losses": 0},
             "second": {"wins": 0, "draws": 0, "losses": 0}}
    lengths = []
    for i in range(games):
        candidate = candidate_factory(seed+2*i)
        opponent = opponent_factory(seed+2*i+1)
        sign = 1 if i % 2 == 0 else -1
        winner, moves = play_match(game, candidate if sign == 1 else opponent,
                                   opponent if sign == 1 else candidate)
        outcome = winner * sign
        key = "wins" if outcome > 0 else "losses" if outcome < 0 else "draws"
        seats["first" if sign == 1 else "second"][key] += 1
        wins += outcome > 0
        draws += outcome == 0
        losses += outcome < 0
        lengths.append(len(moves))
    score = (wins+0.5*draws)/games
    # Distribution-free bound for independent bounded scores (draw = 0.5).
    radius = math.sqrt(math.log(40)/(2*games))
    return {"games": games, "seed": seed, "wins": wins, "draws": draws, "losses": losses,
            "score": score, "score_95pct_hoeffding": [max(0,score-radius), min(1,score+radius)],
            "relative_elo_from_score": 400*math.log10(score/(1-score)) if 0 < score < 1 else None,
            "by_seat": seats, "mean_moves": float(np.mean(lengths))}

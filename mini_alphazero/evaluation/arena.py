import math
import numpy as np


def play_match(game, first, second, start=None):
    state, moves = game.initial_state() if start is None else start, []
    while (value := game.terminal_value(state)) is None:
        agent = first if state.to_play == 1 else second
        action = agent.choose(state)
        if action not in game.legal_actions(state):
            raise ValueError(f"Agent chose illegal action {action}")
        moves.append(action)
        state = game.next_state(state, action)
    return int(value * state.to_play), moves


def arena(game, candidate_factory, opponent_factory, games=40, seed=1000,
          opening_plies=0, opening_seed=71000):
    """Alternate seats. Optionally play the same random opening in both colors."""
    if games < 2 or games % 2:
        raise ValueError("Use an even number of games >= 2 for balanced seats")
    if type(opening_plies) is not int or opening_plies < 0:
        raise ValueError("opening_plies must be a nonnegative integer")
    wins = draws = losses = 0
    seats = {"first": {"wins": 0, "draws": 0, "losses": 0},
             "second": {"wins": 0, "draws": 0, "losses": 0}}
    lengths, pairs = [], []
    passes = passed_games = 0
    pass_action = getattr(game, "pass_action", None)
    for i in range(games):
        candidate = candidate_factory(seed+2*i)
        opponent = opponent_factory(seed+2*i+1)
        sign = 1 if i % 2 == 0 else -1
        if i % 2 == 0:
            start, prefix = game.initial_state(), []
            if opening_plies:
                opening_rng = np.random.default_rng([opening_seed, i // 2])
                for _ in range(opening_plies):
                    legal = game.legal_actions(start)
                    if not legal:
                        break
                    action = int(opening_rng.choice(legal))
                    start = game.next_state(start, action)
                    prefix.append(action)
                pairs.append({"moves": prefix})
        winner, moves = play_match(game, candidate if sign == 1 else opponent,
                                   opponent if sign == 1 else candidate, start)
        outcome = winner * sign
        key = "wins" if outcome > 0 else "losses" if outcome < 0 else "draws"
        seats["first" if sign == 1 else "second"][key] += 1
        wins += outcome > 0
        draws += outcome == 0
        losses += outcome < 0
        lengths.append(len(prefix) + len(moves))
        if opening_plies:
            pairs[-1]["first" if sign == 1 else "second"] = outcome
        if pass_action is not None:
            n_passes = prefix.count(pass_action) + moves.count(pass_action)
            passes += n_passes
            passed_games += n_passes > 0
    score = (wins+0.5*draws)/games
    # Distribution-free bound for independent bounded scores (draw = 0.5).
    units = len(pairs) if pairs else games
    radius = math.sqrt(math.log(40)/(2*units))
    report = {"games": games, "seed": seed, "wins": wins, "draws": draws, "losses": losses,
            "score": score, "score_95pct_hoeffding": [max(0,score-radius), min(1,score+radius)],
            "relative_elo_from_score": 400*math.log10(score/(1-score)) if 0 < score < 1 else None,
            "by_seat": seats, "mean_moves": float(np.mean(lengths))}
    if pairs:
        report.update(opening_plies=opening_plies, opening_seed=opening_seed, opening_pairs=pairs)
    if pass_action is not None:
        report.update(total_passes=passes, games_with_pass=passed_games)
    return report

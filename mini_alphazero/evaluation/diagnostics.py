"""Equal-weight position diagnostics against the independent bitboard solution."""
from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import math
import time

import numpy as np

from ..agents import MCTS
from ..factory import make_agent
from ..games import TicTacToe
from ..models import NeuralEvaluator, PolicyAgent
from .exact import orbit_key, solved_positions


@dataclass
class ErrorTotals:
    absolute: float = 0.
    squared: float = 0.
    signed: float = 0.

    def add(self, error):
        self.absolute += abs(error)
        self.squared += error * error
        self.signed += error

    def metrics(self, n):
        return {"mae": self.absolute / n, "rmse": math.sqrt(self.squared / n), "bias": self.signed / n}


@dataclass
class PositionTotals:
    positions: int = 0
    optimal: int = 0
    choices_that_matter: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    win_to_draw: int = 0
    win_to_loss: int = 0
    draw_to_loss: int = 0
    prior_mass: float = 0.
    raw: ErrorTotals = field(default_factory=ErrorTotals)
    backed: ErrorTotals = field(default_factory=ErrorTotals)

    def add(self, value, chosen, meaningful, raw, backed, mass):
        self.positions += 1
        self.optimal += int(value == chosen)
        self.choices_that_matter += int(meaningful)
        self.wins += int(value == 1)
        self.draws += int(value == 0)
        self.losses += int(value == -1)
        self.win_to_draw += int(value == 1 and chosen == 0)
        self.win_to_loss += int(value == 1 and chosen == -1)
        self.draw_to_loss += int(value == 0 and chosen == -1)
        if raw is not None:
            self.raw.add(raw - value)
            self.prior_mass += mass
        if backed is not None:
            self.backed.add(backed - value)

    def metrics(self, has_network, has_search):
        errors = self.positions - self.optimal
        result = {"positions": self.positions, "optimal": self.optimal,
                  "optimal_fraction": self.optimal / self.positions,
                  "choices_that_matter": self.choices_that_matter,
                  "optimal_fraction_when_choice_matters":
                      1 - errors / self.choices_that_matter if self.choices_that_matter else None,
                  "exact_wins": self.wins, "exact_draws": self.draws, "unavoidable_losses": self.losses,
                  "win_to_draw": self.win_to_draw, "win_to_loss": self.win_to_loss,
                  "draw_to_loss": self.draw_to_loss}
        if has_network:
            result.update(network_value=self.raw.metrics(self.positions),
                          optimal_prior_mass=self.prior_mass / self.positions)
        if has_search:
            result["search_value"] = self.backed.metrics(self.positions)
        return result


def diagnose(kind, model=None, simulations=64, seed=90000, replay_orbits=None):
    """One seeded greedy decision per reachable nonterminal board, including orientations."""
    game = TicTacToe()
    has_network = kind in ("policy", "neural")
    has_search = kind in ("uct", "neural")
    evaluator = NeuralEvaluator(game, model) if has_network else None
    totals = PositionTotals()
    strata = defaultdict(lambda: defaultdict(PositionTotals))
    examples, choices = {}, bytearray()
    started = time.perf_counter()
    for position in solved_positions():
        state = position.state
        rng = np.random.default_rng([seed, position.key])
        prior = raw = backed = mass = search = None
        if has_network:
            prior, raw = evaluator(state)
            mass = float(sum(prior[a] for a in position.optimal_actions))
            agent = (PolicyAgent(evaluator, rng) if kind == "policy"
                     else MCTS(game, evaluator, simulations, rng=rng))
        else:
            agent = make_agent(game, kind, rng, simulations)
        if has_search:
            search = agent.search(state)  # No root noise, temperature zero.
            action, backed = int(search.policy.argmax()), search.root_value
        else:
            action = agent.choose(state)
        value, chosen = position.value, position.action_values[action]
        if chosen is None:
            raise ValueError(f"Illegal action {action} for {state}")
        meaningful = any(v is not None and v != value for v in position.action_values)
        groups = {"player": "X" if state.to_play == 1 else "O",
                  "stage": "early_0_2" if position.ply < 3 else "middle_3_5" if position.ply < 6 else "late_6_8",
                  "tactic": position.tactic, "exact_value": str(value)}
        if replay_orbits is not None:
            groups["replay_orbit"] = "present" if orbit_key(state) in replay_orbits else "absent"
        for count in [totals, *(strata[dim][group] for dim, group in groups.items())]:
            count.add(value, chosen, meaningful, raw, backed, mass)
        choices.append(action)
        transition = f"{value} to {chosen}"
        if chosen != value and transition not in examples:
            examples[transition] = {"board": list(state.board), "to_play": state.to_play, "ply": position.ply,
                                    "tactic": position.tactic, "chosen": action, "action_values": position.action_values,
                                    "optimal_actions": position.optimal_actions, "network_value": raw,
                                    "priors": prior.tolist() if prior is not None else None,
                                    "visits": search.visits.tolist() if has_search else None}
    return {"agent": kind, "seed": seed, "simulations": simulations if has_search else 0,
            "overall": totals.metrics(has_network, has_search),
            "by": {dim: {group: c.metrics(has_network, has_search) for group, c in counts.items()}
                   for dim, counts in strata.items()}, "first_errors": examples,
            "choices_sha256": hashlib.sha256(choices).hexdigest(), "seconds": time.perf_counter() - started}

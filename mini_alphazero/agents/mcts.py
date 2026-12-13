"""Classical UCT and neural PUCT share a tree and a perspective convention."""

from dataclasses import dataclass, field
import math
import numpy as np
from ..games.base import State


@dataclass
class Node:
    state: State
    prior: float = 1.0
    visits: int = 0
    value_sum: float = 0.0
    children: dict = field(default_factory=dict)

    @property
    def mean_value(self):
        return self.value_sum / self.visits if self.visits else 0.0


@dataclass
class SearchResult:
    policy: np.ndarray
    visits: np.ndarray
    q_values: np.ndarray
    priors: np.ndarray
    root_value: float
    leaf_value: float


def visit_policy(visits, legal, temperature, rng):
    if temperature < 0 or not math.isfinite(temperature):
        raise ValueError("Temperature must be finite and nonnegative")
    result = np.zeros(len(visits), dtype=np.float64)
    legal = np.asarray(legal, dtype=int)
    counts = np.asarray(visits, dtype=float)[legal]
    if temperature == 0:
        best = legal[counts == counts.max()]
        result[int(rng.choice(best))] = 1.0
    else:
        # A log-domain calculation also works for very small positive temperatures.
        positive = counts > 0
        if not positive.any():
            result[legal] = 1 / len(legal)
        else:
            logs = np.log(counts[positive])
            # Shift before division. At subnormal temperatures a negative overflow
            # means exactly the desired zero weight, while maxima still give exp(0).
            with np.errstate(over="ignore"):
                weights = np.exp((logs - logs.max()) / temperature)
            result[legal[positive]] = weights / weights.sum()
    return result


class RolloutEvaluator:
    """Uniform priors and a complete random playout, with no neural network."""
    def __init__(self, game, rng):
        self.game, self.rng = game, rng

    def __call__(self, state):
        legal = self.game.legal_actions(state)
        policy = np.zeros(self.game.action_size)
        policy[list(legal)] = 1 / len(legal)
        leaf_player = state.to_play
        current = state
        while (value := self.game.terminal_value(current)) is None:
            action = int(self.rng.choice(self.game.legal_actions(current)))
            current = self.game.next_state(current, action)
        return policy, value * current.to_play * leaf_player


class MCTS:
    def __init__(self, game, evaluator, simulations=64, c=1.5, mode="puct", seed=0, rng=None):
        if not isinstance(simulations, int) or simulations < 1:
            raise ValueError("simulations must be a positive integer")
        if mode not in ("uct", "puct") or not math.isfinite(c) or c <= 0:
            raise ValueError("Use uct/puct and a finite positive exploration constant")
        self.game, self.evaluator = game, evaluator
        self.simulations, self.c, self.mode = simulations, c, mode
        self.rng = rng if rng is not None else np.random.default_rng(seed)

    def expand(self, node):
        terminal = self.game.terminal_value(node.state)
        if terminal is not None:
            return terminal
        priors, value = self.evaluator(node.state)
        priors = np.asarray(priors, dtype=float)
        legal = self.game.legal_actions(node.state)
        if priors.shape != (self.game.action_size,) or not np.isfinite(priors).all():
            raise ValueError("Evaluator returned invalid policy")
        if not math.isfinite(float(value)) or abs(value) > 1.000001:
            raise ValueError("Evaluator value must be in [-1, 1]")
        probabilities = np.maximum(priors[list(legal)], 0)
        with np.errstate(over="ignore"):
            total = probabilities.sum()
        if math.isinf(total):
            probabilities /= probabilities.max()
            total = probabilities.sum()
        probabilities = probabilities / total if total > 0 else np.ones(len(legal))/len(legal)
        node.children = {a: Node(self.game.next_state(node.state, a), float(p))
                         for a, p in zip(legal, probabilities)}
        return float(value)

    def select(self, node):
        scale = (math.log(max(1, node.visits)) if self.mode == "uct"
                 else math.sqrt(max(1, node.visits)))
        best_score, best = -math.inf, []
        for child in node.children.values():
            # The child speaks for the opponent. Negate before comparing our moves.
            q = -child.mean_value
            if self.mode == "uct":
                score = (q + self.c * math.sqrt(scale/child.visits)
                         if child.visits else math.inf)
            else:
                score = q + self.c * child.prior * scale/(1+child.visits)
            if score > best_score:
                best_score, best = score, [child]
            elif score == best_score:
                best.append(child)
        return best[0] if len(best) == 1 else best[int(self.rng.integers(len(best)))]

    def search(self, state, temperature=0, noise_fraction=0.0, dirichlet_alpha=0.3):
        if not 0 <= noise_fraction <= 1 or not math.isfinite(dirichlet_alpha) or dirichlet_alpha <= 0:
            raise ValueError("Invalid root-noise settings")
        if self.game.terminal_value(state) is not None:
            raise ValueError("Cannot search a finished game")
        root = Node(state)
        leaf_value = self.expand(root)
        if noise_fraction:
            noise = self.rng.dirichlet(np.full(len(root.children), dirichlet_alpha))
            for child, sample in zip(root.children.values(), noise):
                child.prior = (1-noise_fraction)*child.prior + noise_fraction*sample
        for _ in range(self.simulations):
            node, path = root, [root]
            while node.children:
                node = self.select(node)
                path.append(node)
            value = self.expand(node)
            for ancestor in reversed(path):
                ancestor.visits += 1
                ancestor.value_sum += value
                value = -value
        visits = np.zeros(self.game.action_size, dtype=np.int64)
        q_values = np.zeros(self.game.action_size)
        priors = np.zeros(self.game.action_size)
        for action, child in root.children.items():
            visits[action], q_values[action], priors[action] = child.visits, -child.mean_value, child.prior
        policy = visit_policy(visits, tuple(root.children), temperature, self.rng)
        return SearchResult(policy, visits, q_values, priors, root.mean_value, leaf_value)

    def choose(self, state):
        return int(np.argmax(self.search(state).policy))

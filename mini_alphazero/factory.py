import numpy as np
from .agents import MCTS, RolloutEvaluator, RandomAgent, MinimaxAgent
from .models import NeuralEvaluator, PolicyAgent


def make_agent(game, kind, seed=0, simulations=64, model=None, depth=3):
    if kind == "random":
        return RandomAgent(game, seed)
    if kind == "minimax":
        return MinimaxAgent(game, depth, seed)
    if kind == "uct":
        rng = np.random.default_rng(seed)
        return MCTS(game, RolloutEvaluator(game, rng), simulations, c=1.41421356237, mode="uct", rng=rng)
    if kind in ("neural", "policy"):
        if model is None:
            raise ValueError("A neural/policy agent needs a model checkpoint")
        evaluator = NeuralEvaluator(game, model)
        return (PolicyAgent(evaluator, seed) if kind == "policy" else
                MCTS(game, evaluator, simulations, seed=seed))
    raise ValueError(f"Unknown agent: {kind}")

from pathlib import Path
import numpy as np
import torch
from torch import nn
from ..games.base import encode, make_game


class PolicyValueNet(nn.Module):
    """A deliberately small MLP with separate policy and value heads."""
    def __init__(self, size, action_size, hidden=64):
        super().__init__()
        self.size, self.action_size, self.hidden = size, action_size, hidden
        self.trunk = nn.Sequential(nn.Flatten(), nn.Linear(2*size*size, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.policy_head = nn.Linear(hidden, action_size)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, board):
        features = self.trunk(board)
        return self.policy_head(features), torch.tanh(self.value_head(features)).squeeze(-1)


class NeuralEvaluator:
    """Predictions for one fixed model. Clear or replace after updating weights."""
    def __init__(self, game, model, cache_size=20000):
        if model.size != game.size or model.action_size != game.action_size:
            raise ValueError("Model and game shapes do not match")
        self.game, self.model = game, model
        self.cache, self.cache_size = {}, cache_size
        self.model.eval()

    def clear(self):
        self.cache.clear()
        self.model.eval()

    def __call__(self, state):
        if state in self.cache:
            return self.cache[state]
        result = self.predict(state)
        if self.cache_size > 0:
            if len(self.cache) >= self.cache_size:
                self.cache.clear()
            self.cache[state] = result
        return result

    @torch.inference_mode()
    def predict(self, state):
        device = next(self.model.parameters()).device
        x = torch.from_numpy(encode(self.game, state)).unsqueeze(0).to(device)
        logits, value = self.model(x)
        logits = logits[0].cpu().numpy().astype(float)
        legal = self.game.legal_actions(state)
        if not legal:
            raise ValueError("Evaluator expects a nonterminal state")
        legal_logits = logits[list(legal)]
        scalar = float(value.item())
        if not np.isfinite(legal_logits).all() or not np.isfinite(scalar):
            raise ValueError("Non-finite network prediction")
        weights = np.exp(legal_logits - legal_logits.max())
        policy = np.zeros(self.game.action_size)
        policy[list(legal)] = weights / weights.sum()
        policy.flags.writeable = False
        return policy, scalar


class PolicyAgent:
    """Network-only argmax, useful for separating learning from search strength."""
    def __init__(self, evaluator, seed=0):
        self.evaluator, self.rng = evaluator, np.random.default_rng(seed)

    def choose(self, state):
        policy, _ = self.evaluator(state)
        return int(self.rng.choice(np.flatnonzero(policy == policy.max())))


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_model(model, game, path, metadata=None):
    atomic_save({"format_version": 1, "game": game.name, "hidden": model.hidden,
                 "model": model.state_dict(), "metadata": metadata or {}}, path)


def load_model(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    game = make_game(payload["game"])
    model = PolicyValueNet(game.size, game.action_size, payload["hidden"])
    model.load_state_dict(payload["model"])
    model.eval()
    return game, model, payload.get("metadata", {})

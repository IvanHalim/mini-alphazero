from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math
import numpy as np
import torch
from torch.nn import functional as F
from ..games.base import State, encode, make_game
from ..agents.mcts import MCTS
from ..models.network import PolicyValueNet, NeuralEvaluator, atomic_save, save_model


@dataclass
class TrainConfig:
    game: str = "tictactoe"
    hidden: int = 64
    games_per_iteration: int = 32
    simulations: int = 64
    steps_per_iteration: int = 80
    batch_size: int = 64
    learning_rate: float = 0.003
    weight_decay: float = 0.0001
    buffer_size: int = 10000
    temperature_moves: int = 6
    noise_fraction: float = 0.25
    dirichlet_alpha: float = 0.3
    augment: bool = True
    seed: int = 7

    def validate(self):
        make_game(self.game)
        for name in ("hidden", "games_per_iteration", "simulations", "steps_per_iteration", "batch_size", "buffer_size"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.temperature_moves < 0 or not isinstance(self.temperature_moves, int):
            raise ValueError("temperature_moves must be a nonnegative integer")
        if not 0 <= self.noise_fraction <= 1:
            raise ValueError("noise_fraction must be in [0, 1]")
        for name in ("learning_rate", "dirichlet_alpha"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")


@dataclass(frozen=True)
class Example:
    state: State
    policy: tuple[float, ...]
    value: float

    def __post_init__(self):
        if not isinstance(self.policy, tuple):
            object.__setattr__(self, "policy", tuple(float(p) for p in self.policy))


def augment_example(game, example, symmetry):
    """Rotate/reflect both input and target; the Othello pass slot stays fixed."""
    if symmetry not in range(8):
        raise ValueError("symmetry must be 0..7")
    x = encode(game, example.state)
    pi = np.asarray(example.policy, dtype=np.float32).copy()
    spatial = pi[:game.size*game.size].reshape(game.size, game.size)
    k = symmetry % 4
    x, spatial = np.rot90(x, k, axes=(1,2)), np.rot90(spatial, k)
    if symmetry >= 4:
        x, spatial = np.flip(x, axis=2), np.flip(spatial, axis=1)
    pi[:game.size*game.size] = spatial.reshape(-1)
    return x.copy(), pi, example.value


def self_play(game, evaluator, config, rng):
    state, trajectory = game.initial_state(), []
    search = MCTS(game, evaluator, simulations=config.simulations, rng=rng)
    move = 0
    while (terminal := game.terminal_value(state)) is None:
        temperature = 1.0 if move < config.temperature_moves else 0.0
        result = search.search(state, temperature=1.0, noise_fraction=config.noise_fraction,
                               dirichlet_alpha=config.dirichlet_alpha)
        # Train against normalized visits; cool the action sampler later in a game.
        if temperature:
            action = int(rng.choice(game.action_size, p=result.policy))
        else:
            best = np.flatnonzero(result.visits == result.visits.max())
            action = int(rng.choice(best))
        trajectory.append((state, tuple(float(p) for p in result.policy)))
        state = game.next_state(state, action)
        move += 1
    absolute_winner = terminal * state.to_play
    return [Example(s, pi, float(absolute_winner*s.to_play)) for s, pi in trajectory]


def training_step(model, optimizer, game, buffer, config, rng):
    indices = rng.integers(0, len(buffer), size=config.batch_size)
    rows = [augment_example(game, buffer[int(i)], int(rng.integers(8)) if config.augment else 0)
            for i in indices]
    x = torch.from_numpy(np.stack([r[0] for r in rows]))
    target_pi = torch.from_numpy(np.stack([r[1] for r in rows]))
    target_z = torch.tensor([r[2] for r in rows], dtype=torch.float32)
    model.train()
    logits, values = model(x)
    # Full action-space cross entropy teaches the network to avoid illegal moves.
    policy_loss = -(target_pi * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    value_loss = F.mse_loss(values, target_z)
    loss = policy_loss + value_loss
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    optimizer.step()
    return float(policy_loss.item()), float(value_loss.item())


class Trainer:
    """Single-process CPU training; checkpointed RNG, optimizer and replay data."""
    def __init__(self, config):
        config.validate()
        self.config, self.game = config, make_game(config.game)
        torch.manual_seed(config.seed)
        self.rng = np.random.default_rng(config.seed)
        self.model = PolicyValueNet(self.game.size, self.game.action_size, config.hidden)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate,
                                           weight_decay=config.weight_decay)
        self.buffer = deque(maxlen=config.buffer_size)
        self.iteration, self.history = 0, []

    def run(self, iterations=1, output_dir=None, verbose=True):
        if not isinstance(iterations, int) or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        for _ in range(iterations):
            # Never reuse prediction caches after an optimizer update.
            evaluator = NeuralEvaluator(self.game, self.model)
            outcomes = {"first_wins": 0, "draws": 0, "second_wins": 0}
            positions = 0
            for _ in range(self.config.games_per_iteration):
                examples = self_play(self.game, evaluator, self.config, self.rng)
                self.buffer.extend(examples)
                positions += len(examples)
                winner = examples[0].value
                outcomes["first_wins" if winner > 0 else "second_wins" if winner < 0 else "draws"] += 1
            losses = [training_step(self.model, self.optimizer, self.game, self.buffer, self.config, self.rng)
                      for _ in range(self.config.steps_per_iteration)]
            self.iteration += 1
            record = {"iteration": self.iteration, "positions": positions,
                      "buffer_size": len(self.buffer), "policy_loss": float(np.mean([p for p,v in losses])),
                      "value_loss": float(np.mean([v for p,v in losses])), **outcomes}
            self.history.append(record)
            if output_dir:
                directory = Path(output_dir)
                self.save(directory / "training.pt")
                save_model(self.model, self.game, directory/"model.pt",
                           {"iterations": self.iteration, "config": asdict(self.config), "trained_by": "self-play"})
                (directory/"history.json").write_text(json.dumps(self.history, indent=2)+"\n")
            if verbose:
                print(json.dumps(record), flush=True)
        self.model.eval()
        return self.history

    def save(self, path):
        rows = [{"board": e.state.board, "to_play": e.state.to_play,
                 "policy": e.policy, "value": e.value} for e in self.buffer]
        atomic_save({"format_version": 1, "config": asdict(self.config), "model": self.model.state_dict(),
                     "optimizer": self.optimizer.state_dict(), "iteration": self.iteration,
                     "history": self.history, "buffer": rows, "rng": self.rng.bit_generator.state,
                     "torch_rng": torch.get_rng_state()}, path)

    @classmethod
    def resume(cls, path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != 1:
            raise ValueError("Unsupported training checkpoint")
        trainer = cls(TrainConfig(**payload["config"]))
        trainer.model.load_state_dict(payload["model"])
        trainer.optimizer.load_state_dict(payload["optimizer"])
        trainer.iteration, trainer.history = payload["iteration"], payload["history"]
        trainer.buffer.extend(Example(State(tuple(r["board"]), r["to_play"]), tuple(r["policy"]), r["value"])
                              for r in payload["buffer"])
        trainer.rng.bit_generator.state = payload["rng"]
        torch.set_rng_state(payload["torch_rng"])
        return trainer

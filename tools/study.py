"""Train fixed schedules and evaluate every scheduled checkpoint on one CPU thread."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mini_alphazero.evaluation import arena
from mini_alphazero.factory import make_agent
from mini_alphazero.models import load_model, save_model
from mini_alphazero.training import TrainConfig, Trainer


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def train(config, milestones, directory, state_path):
    trainer = Trainer(config)
    rows = []
    elapsed = 0.0
    positions = 0
    replay_orbits = {}
    for i in range(milestones[-1] + 1):
        if i:
            start = time.perf_counter()
            trainer.run(1, verbose=False)
            elapsed += time.perf_counter() - start
            row = trainer.history[-1]
            positions += row["positions"]
            rows.append({**row, "total_positions": positions, "games": i * config.games_per_iteration,
                         "updates": i * config.steps_per_iteration, "training_seconds": elapsed})
            trainer.save(state_path)
        if i in milestones:
            if config.game == "tictactoe":
                from mini_alphazero.evaluation.exact import orbit_key
                replay_orbits[str(i)] = sorted({orbit_key(e.state) for e in trainer.buffer})
            save_model(trainer.model, trainer.game, directory / f"model-{i:03d}.pt",
                       {"iterations": i, "config": asdict(config), "trained_by": "self-play" if i else "initialization"})
    write_json(directory / "training.json", {"config": asdict(config), "milestones": milestones,
               "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
               "device": "cpu", "threads": torch.get_num_threads(), "history": rows,
               "replay_orbits": replay_orbits})
    print(f"{directory}: {positions} positions in {elapsed:.1f}s", flush=True)


def evaluate(plan, config, variant, milestones, directory):
    from mini_alphazero.evaluation.diagnostics import diagnose

    rows = []
    replay_orbits = json.loads((directory / "training.json").read_text())["replay_orbits"]
    for i in milestones:
        game, model, meta = load_model(directory / f"model-{i:03d}.pt")
        if meta["config"] != asdict(config) or meta["iterations"] != i:
            raise ValueError(f"Checkpoint does not match the requested study at {directory}, iteration {i}")
        budgets = plan["budgets"] if i in (0, milestones[-1]) else plan["intermediate_budgets"]
        if variant != "standard":
            if i == 0:
                continue  # Same initialization as the paired standard seed.
            budgets = [0, max(budgets)]
        for budget in budgets:
            kind = "neural" if budget else "policy"
            row = {"iteration": i, "agent": kind, "simulations": budget, "matches": {}}
            start = time.perf_counter()
            if game.name == "tictactoe":
                # Keep this comparison set fixed from initialization to the last
                # checkpoint. Orbit IDs are used only for reporting after training.
                row["positions"] = diagnose(kind, model, budget, plan["position_seed"],
                                            replay_orbits=set(replay_orbits[str(milestones[-1])]))
            for opponent in plan["opponents"]:
                match_start = time.perf_counter()
                result = arena(game, lambda seed: make_agent(game, kind, seed, budget, model),
                               lambda seed: make_agent(game, opponent, seed, depth=plan["opponent_depth"]),
                               games=plan["evaluation_games"], seed=plan["match_seed"])
                row["matches"][opponent] = {**result, "seconds": time.perf_counter() - match_start}
            row["evaluation_seconds"] = time.perf_counter() - start
            rows.append(row)
            print(f"{directory}: evaluated iteration {i}, {budget} simulations", flush=True)
    report = {"plan": plan, "variant": variant, "training_seed": config.seed, "game": config.game, "rows": rows}
    if replay_orbits:
        report["replay_partition_iteration"] = milestones[-1]
    write_json(directory / "evaluation.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Study JSON with a companion training config")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, help="Separate directory for the latest resumable states")
    parser.add_argument("--phase", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--quick", action="store_true", help="One tiny training iteration and four matches per matchup")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--milestones", type=int, nargs="+", help="Increasing checkpoint iterations, starting at zero")
    parser.add_argument("--variant", choices=("standard", "no_noise", "no_symmetry"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan = json.loads(args.config.read_text())
    base = TrainConfig(**json.loads((args.config.parent / plan["training_config"]).read_text()))
    if args.quick:
        base = replace(base, games_per_iteration=2, simulations=8, steps_per_iteration=3, batch_size=8)
        plan.update(seeds=plan["seeds"][:1], milestones=[0, 1], budgets=[0, 8], variants=["standard"],
                    evaluation_games=4, intermediate_budgets=[0, 8])
    if args.seeds:
        plan["seeds"] = args.seeds
    if args.milestones:
        plan["milestones"] = args.milestones
    if args.variant:
        plan["variants"] = [args.variant]
    steps = plan["milestones"]
    if len(steps) < 2 or steps[0] != 0 or steps != sorted(set(steps)):
        parser.error("Milestones must begin at 0 and increase strictly")
    for variant in plan["variants"]:
        milestones = steps if variant == "standard" else [0, steps[-1]]
        for seed in plan["seeds"]:
            config = replace(base, seed=seed)
            if variant == "no_noise":
                config = replace(config, noise_fraction=0.0)
            if variant == "no_symmetry":
                config = replace(config, augment=False)
            run = Path(config.game) / variant / f"seed-{seed}"
            directory = args.output / run
            directory.mkdir(parents=True, exist_ok=True)
            if args.phase in ("train", "all"):
                train(config, milestones, directory, (args.state_dir or args.output) / run / "latest-training.pt")
            if args.phase in ("evaluate", "all"):
                evaluate(plan, config, variant, milestones, directory)


if __name__ == "__main__":
    main()

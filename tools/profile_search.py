"""Time fixed self-play workloads and fingerprint every replay target."""
import argparse
import cProfile
import hashlib
import json
from pathlib import Path
import platform
import pstats
import statistics
import sys
import time

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Checkout containing the implementation to measure")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from mini_alphazero.training import TrainConfig, Trainer, self_play
    from mini_alphazero.models import NeuralEvaluator

    torch.set_num_threads(1)
    report = {"python": platform.python_version(), "torch": str(torch.__version__),
              "numpy": np.__version__, "threads": 1, "runs": []}
    for game in ("tictactoe", "othello6"):
        config = TrainConfig(game=game, seed=23, simulations=32, games_per_iteration=4)

        def workload():
            trainer = Trainer(config)
            evaluator = NeuralEvaluator(trainer.game, trainer.model)
            start = time.perf_counter()
            rows = [e for _ in range(config.games_per_iteration)
                    for e in self_play(trainer.game, evaluator, config, trainer.rng)]
            elapsed = time.perf_counter() - start
            payload = [(e.state.board, e.state.to_play, e.policy, e.value) for e in rows]
            return elapsed, len(rows), hashlib.sha256(json.dumps(payload).encode()).hexdigest()

        profiler = cProfile.Profile()
        profiler.runcall(workload)
        stats = pstats.Stats(profiler)
        project_calls = [(Path(path).name + "." + name, n, round(cumulative, 4))
                         for (path, _, name), (_, n, _, cumulative, _) in stats.stats.items()
                         if "mini_alphazero/" in path]
        repeats = [workload() for _ in range(3)]
        seconds, positions, digests = zip(*repeats)
        assert len(set(digests)) == 1
        report["runs"].append({"game": game, "seed": config.seed, "simulations": config.simulations,
                               "games": config.games_per_iteration, "positions": positions[0],
                               "target_sha256": digests[0], "seconds": seconds,
                               "positions_per_second": positions[0] / statistics.median(seconds),
                               "profile_top_cumulative": sorted(project_calls, key=lambda x: -x[2])[:12]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

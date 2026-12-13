"""Solve every reachable nonterminal Tic-Tac-Toe board and grade an agent."""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mini_alphazero.evaluation.diagnostics import diagnose
from mini_alphazero.models import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("neural", "policy", "random", "minimax", "uct"), default="neural")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/tictactoe.pt")
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--seed", type=int, default=90000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = None
    if args.agent in ("neural", "policy"):
        game, model, _ = load_model(args.checkpoint)
        if game.name != "tictactoe":
            parser.error("Exact diagnostics require a Tic-Tac-Toe checkpoint")
    report = diagnose(args.agent, model, args.simulations, args.seed)
    if model is not None:
        report["checkpoint"] = args.checkpoint.name
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()

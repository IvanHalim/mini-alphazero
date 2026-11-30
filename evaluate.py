"""Evaluate a checkpoint against a baseline, with balanced seats."""
import argparse
import json
from pathlib import Path
import torch
from mini_alphazero.models import load_model
from mini_alphazero.factory import make_agent
from mini_alphazero.evaluation import arena


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/tictactoe.pt"))
    parser.add_argument("--agent", choices=("neural","policy"), default="neural")
    parser.add_argument("--opponent", choices=("random","uct","minimax"), default="minimax")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    game, model, metadata = load_model(args.checkpoint)
    report = arena(game,
                   lambda seed: make_agent(game,args.agent,seed,args.simulations,model),
                   lambda seed: make_agent(game,args.opponent,seed,args.simulations),
                   args.games,args.seed)
    report.update(game=game.name, agent=args.agent, opponent=args.opponent,
                  simulations=args.simulations, checkpoint=str(args.checkpoint), metadata=metadata)
    rendered = json.dumps(report,indent=2)+"\n"
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(rendered)


if __name__ == "__main__":
    main()

"""Run CPU self-play training, or resume at an iteration boundary."""
import argparse
import json
from pathlib import Path
import torch
from mini_alphazero.training import TrainConfig, Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON config; defaults to configs/tictactoe.json")
    parser.add_argument("--resume", type=Path, help="Full training.pt checkpoint")
    parser.add_argument("--iterations", type=int, default=12, help="Number of additional iterations")
    parser.add_argument("--output", type=Path, default=Path("runs/tictactoe"))
    args = parser.parse_args()
    if args.resume and args.config:
        parser.error("A resume restores its saved config; omit --config")
    torch.set_num_threads(1)
    if args.resume:
        trainer = Trainer.resume(args.resume)
    else:
        path = args.config or Path(__file__).resolve().parent/"configs/tictactoe.json"
        trainer = Trainer(TrainConfig(**json.loads(path.read_text())))
    trainer.run(args.iterations, args.output)
    print(f"Saved model and resumable training state to {args.output.resolve()}")


if __name__ == "__main__":
    main()

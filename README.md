# Mini-AlphaZero Learning Lab

Train a small policy/value network by playing both sides of a board game. The same Python search and training loop runs Tic-Tac-Toe and 6×6 or 8×8 Othello on a CPU. The ZIP includes a playable local app, a standalone lesson, compact checkpoints and measured learning curves.

**Start with the build-along notebook.** Its 44 executable cells implement the rules, PUCT, self-play, training and an interactive board. Work through a numerical backup, calculate both loss gradients, then find a move the trained policy gets wrong. The notebook trains fresh weights and works independently of the project folder. [Open the notebook](Build_Mini_AlphaZero_Step_by_Step.ipynb)

**Measured result.** Across training seeds 7, 19 and 41, the Tic-Tac-Toe network's mean optimal-action rate rose from **60.7% to 92.2%** over all 4,520 reachable nonterminal boards. Adding 64 simulations to each trained network raised it to **99.2%**. In 6×6 Othello, 24-simulation search improved against random play in all three runs. Two of the three final agents lost every standard-opening game against depth-2 minimax. The report includes both seats, failed comparisons, uncertainty and runtimes. [Improvement report](IMPROVEMENT_REPORT.md)

## Install and play

Extract the ZIP, open the directory containing this README and use Python 3.10 or later. On macOS or Linux run the following commands. On Windows PowerShell activate the environment with `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[learn,dev]"
python play.py
```

Open **http://127.0.0.1:8765**. Use Ctrl+C to stop the local server or `--port 8766` to use a different port. Core play and training require only NumPy and PyTorch. For a smaller Linux or Windows CPU installation, install PyTorch first with `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

The browser supports either seat, undo, hints, search budgets and a separate view of the analyzed position with priors, visits and parent-perspective Q values. It loads the original Tic-Tac-Toe starter and the first configured 6×6 Othello seed at iteration 12. Random, rollout UCT and minimax work on all three boards. For 8×8 neural play, load a matching model with `--checkpoint`. The app uses local assets and keeps up to 32 independent sessions.

```bash
python -m notebook Build_Mini_AlphaZero_Step_by_Step.ipynb
python play.py --cli
python play.py --cli --game othello6 --human -1 --simulations 24
```

Use a live Python kernel for the widget. The lesson runs 144 Tic-Tac-Toe self-play games and a two-game Othello exercise. Terminal play uses zero-based square indices and the Othello pass action is `size * size`. Enter `q` to quit.

## Follow one training example

1. The immutable state holds an absolute board and the side to move. Encoding makes two planes for that side's pieces and the opponent's pieces.
2. A small MLP predicts one logit per action and a bounded value for the mover. Inference normalizes over legal actions. The 3×3 network has 6,026 parameters.
3. PUCT expands a fresh root, then performs the configured number of simulations. Each child stores values for its own player. The parent uses the negative of the child's mean. A pass also changes the player.
4. Self-play adds Dirichlet noise at each move's root and samples early moves. Later it chooses a most-visited move. Every replay policy is the normalized visit vector, including on late moves.
5. At game end, the rules supply the result for the terminal player. Multiplying by the terminal side and the replay state's side gives the value target for that example. Draws give zero for both players.
6. Minibatches sample the replay buffer with replacement. A rotation or reflection moves the board and spatial policy together. The pass slot stays fixed. The two losses are full-action cross entropy against visits and MSE against the self-play outcome. Adam uses weight decay and gradients are clipped at norm 5.

Evaluation uses clean priors, greedy decisions and seeded tie breaking. Exact solver labels and arena results are used only for measurement. The engine assumes alternating, deterministic, two-player, zero-sum games with perfect information.

## Fast validation

```bash
python -m pytest -q
python tools/build_notebook.py --check
python tools/verify_evidence.py
python tools/study.py --config configs/study_tictactoe.json --quick --output runs/quick
python tools/study.py --config configs/study_othello6.json --quick --output runs/quick
python tools/diagnose.py --agent neural --simulations 64 --output runs/starter-exact.json
```

The quick profile uses one seed, two self-play games, three gradient updates and four games per matchup. Its Tic-Tac-Toe diagnostic still visits every reachable unfinished board. The normal test suite includes focused contracts and split/resume checks. The longer strength experiments run separately.

## Reproduce the learning study

```bash
python tools/study.py --config configs/study_tictactoe.json --output runs/study
python tools/study.py --config configs/study_othello6.json --output runs/study
python tools/plot_study.py --input runs/study
```

The configurations specify training seeds, evaluation seeds, opponents, checkpoint iterations and budgets. Each run saves inference snapshots, iteration losses, cumulative games/positions/updates, wall time and a resumable training state. Use `--phase train` or `--phase evaluate` to run the phases separately. Use `--state-dir runs/study-state` to keep full optimizer/replay files apart from compact evidence. Each evaluation rebuilds its agents with separate evaluation RNGs. [Study configurations](configs/) · [Per-seed evidence](evidence/) · [Cross-seed summary](evidence/summary.json)

| Tic-Tac-Toe configuration | Optimal actions on boards | Match score vs. random | Match score vs. perfect minimax |
| --- | ---: | ---: | ---: |
| Initial network | 60.7% | 0.575 | 0.006 |
| Trained network | 92.2% | 0.978 | 0.481 |
| Initial network + 64 simulations | 97.7% | 0.933 | 0.331 |
| Trained network + 64 simulations | 99.2% | 0.975 | 0.489 |

Each board receives one vote in the second column. The last two columns count **actual games**, 60 per seed per opponent, alternating seats. Score is `(wins + 0.5 * draws) / games`. Against perfect Tic-Tac-Toe play the best possible score from the opening is 0.5. Each entry is the mean of three seeds. The exact JSON also reports win-to-draw, win-to-loss, draw-to-loss, unavoidable losses, raw and backed-up value error, and breakdowns by player, stage and tactic.

![Tic-Tac-Toe learning curves for all three seeds](evidence/tictactoe_learning.png)

## Train, resume and inspect a checkpoint

```bash
python train.py --config configs/tictactoe.json --iterations 12 --output runs/my_tictactoe
python train.py --resume checkpoints/tictactoe_training.pt --iterations 6 --output runs/continued
python play.py --checkpoint runs/continued/model.pt
python evaluate.py --checkpoint checkpoints/tictactoe.pt --opponent minimax --games 100 --simulations 64
python evaluate.py --checkpoint checkpoints/tictactoe.pt --agent policy --opponent random --games 100
python tools/benchmark.py --output runs/starter-arena.json
```

`--iterations` counts additional iterations. `train.py` saves `model.pt` for inference, `history.json` for inspection and `training.pt` for continuation at each completed iteration. Resume restores the configuration, model, Adam state, replay, history and NumPy/PyTorch RNG states. Repeat an interrupted iteration from its last completed checkpoint. Use distinct output directories for independent experiments.

The original seed-7 model trained for 384 games and 960 updates. Its seven published 100-game match records reproduced, including **94 draws and 6 losses** for trained PUCT against perfect minimax and **76 draws and 24 losses** for initial PUCT. Those matchups used evaluation seed 20000. The study table above uses seed 60000. [Original arena](benchmarks/arena.json) · [Independent baseline rerun](benchmarks/baseline_reproduction.json) · [Model card](MODEL_CARD.md)

## Othello beyond the opening

A placement brackets and flips opposing discs. Pass is legal only when the mover has no placement and the opponent has one. When neither side can place, disc count determines the winner, even with empty squares. A tie is a draw.

The measured 6×6 study used 192 games per training seed, 48 self-play simulations and 960 updates. At 24 evaluation simulations, final match scores against random were 0.900, 0.900 and 0.875. Against depth-2 minimax, replaying each of 50 random four-ply openings in both colors gave final scores of 0.250, 0.170 and 0.155. Depth counts placements and a forced pass preserves remaining depth. [Paired-opening counts](evidence/othello6/openings/) · [Othello curves](evidence/othello6_learning.png)

```bash
python evaluate.py --checkpoint evidence/othello6/standard/seed-7/model-012.pt --opponent minimax --opponent-depth 2 --simulations 24 --games 100 --seed 60000 --opening-plies 4 --opening-seed 71000
python train.py --resume checkpoints/othello6_training.pt --iterations 1 --output runs/othello6-continued
```

For a longer 6×6 experiment, use the command below. The shipped strength evidence ends at iteration 12. The 8×8 configuration is available for training and the tests exercise its full pipeline.

```bash
python tools/study.py --config configs/study_othello6.json --milestones 0 12 24 48 --output runs/othello-long
```

## Source and verification

| Location | Contents |
| --- | --- |
| `mini_alphazero/games/` | State, encoding, Tic-Tac-Toe and the directional Othello rules |
| `mini_alphazero/agents/` and `models/` | PUCT, rollout UCT, minimax and neural inference |
| `mini_alphazero/training/` | Self-play, replay targets, symmetry, optimizer and resume |
| `mini_alphazero/evaluation/` | Balanced arena, independent bitboard solution and position diagnostics |
| `mini_alphazero/notebook_board.py` and `web/` | Jupyter widget and loopback browser app |
| `evidence/` and `benchmarks/` | Scheduled inference snapshots, raw measurements, plots and validation |
| `tools/` and `tests/` | Experiment, profiling, notebook, browser and packaging commands, regression checks |

To add a game, implement the `Game` protocol, register it in `make_game`, define its action encoding and supply appropriate symmetries. Predictions are cached for a single fixed model. Othello caches placements by immutable state within each game instance. Set `NeuralEvaluator(..., cache_size=0)` or `Othello(6, placement_cache_size=0)` to exercise the uncached paths.

```bash
python tools/validate_notebook.py --write-outputs
python tools/profile_search.py --output runs/profile.json
python tools/package_project.py
```

After editing the lesson, run `python tools/build_notebook.py` and then its validator. The generator derives definitions from source. The validator executes the notebook in two fresh IPython processes, including one that blocks all project imports, and exercises the widget callbacks. A separate fresh Jupyter kernel execution is recorded in the report. To repeat the optional browser checks, install Playwright, run `python -m playwright install chromium`, then `python tools/validate_browser.py`.

Validated on Python 3.12.16, PyTorch 2.6.0 and NumPy 2.5.5 on an Apple M1 CPU. The tests check exact continuation on the same stack. Different floating-point kernels can change later self-play. This educational implementation and the supplied artifacts use the MIT license. [AlphaZero paper](https://arxiv.org/abs/1712.01815) · [PyTorch checkpoint guide](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

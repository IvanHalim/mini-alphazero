# Mini-AlphaZero Learning Lab

Build a small game-playing AI with neural networks, Monte Carlo tree search and reinforcement learning. Start with Tic-Tac-Toe, then reuse the engine for 6×6 and 8×8 Othello.

**Start with [Build_Mini_AlphaZero_Step_by_Step.ipynb](Build_Mini_AlphaZero_Step_by_Step.ipynb).** It contains 29 explanation cells, 38 executable cells and five saved charts. It defines the actual rules, search, network, self-play, optimization and interactive board inline. It runs independently of this source folder and does not need the supplied checkpoint.

This is a complete, small learning application. It includes a playable browser UI, a trained Tic-Tac-Toe model, resumable training, baseline agents and reproducible evaluation. The Othello pipeline is implemented and tested, but **a strong trained Othello model is not supplied**.

## Install and run

Requires Python 3.10 or later. No API key, paid service or GPU is needed. Extract the ZIP and open a terminal in the `mini_alphazero` folder containing this README.

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install PyTorch using the [official platform selector](https://pytorch.org/get-started/locally/). For Linux or Windows CPU:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

For macOS, use `python -m pip install torch` instead. Then install the project and learning tools:

```bash
python -m pip install -e ".[learn,dev]"
python -m notebook Build_Mini_AlphaZero_Step_by_Step.ipynb
```

Choose the environment's Python kernel and run the notebook from the top. It trains a small fresh model in about 15–20 seconds on the validation machine; your hardware and software may differ. Its default experiment is 144 self-play games. Saved notebook outputs are examples from that run. Interactive widgets require the live kernel; static previews cannot execute their callbacks.

In a second terminal with the same environment activated:

```bash
python play.py
```

Open **http://127.0.0.1:8765**. The app runs locally and has no external web assets. Use Ctrl+C in the terminal to stop it. An occupied port can be changed with `python play.py --port 8766`.

The app provides:

- Tic-Tac-Toe, Othello 6×6 and Othello 8×8.
- Neural PUCT, network-only, classical rollout UCT, minimax and random opponents.
- First/second seat choice and search budgets from 32 to 256 simulations.
- Undo, game history and inspection without making a move.
- The analyzed board's priors, visits, Q values and value estimate. The analyzed position is shown separately from the live board.
- A learning panel and the measured starter model results.

Neural options appear only for games with a matching checkpoint. For Othello, use UCT or minimax immediately, or train a network and load it as described below. Changing settings starts a new game. Browser sessions are independent; the oldest session is removed after 32 sessions. The server binds to the loopback interface and is intended as a local learning app.

Terminal play is also available:

```bash
python play.py --cli
python play.py --cli --game othello6 --agent minimax --human -1
```

Terminal actions are zero-based squares; Othello's pass is action `size * size`. Enter `q` to quit.

## What the learner does

1. Encode our pieces and the opponent's pieces as two board planes.
2. Predict action logits and a value using a 6,026-parameter MLP for Tic-Tac-Toe.
3. Use PUCT search to turn these predictions into improved move statistics.
4. Play both sides, with root noise and early move sampling for exploration.
5. Store state, normalized visit policy and eventual outcome in a replay buffer.
6. Train with policy cross entropy, value MSE, Adam L2 weight decay and gradient clipping.
7. Evaluate independently against fixed baselines in alternating seats.

Every value is expressed from the player-to-move's perspective. Backups negate the value at every edge, including Othello passes. Terminal outcomes come directly from the rules. There is no minimax supervision, LLM, human game dataset, pretrained external model or hidden heuristic inside the neural training loop.

This implementation rebuilds a tree for each move and uses a small fully connected network. It intentionally leaves out residual towers, batched/distributed actors, tree reuse, resignation and large-scale training. Rotation/reflection augmentation is used for these symmetric games. The policy target always stores normalized visits; late-game move selection is greedy even though its stored target remains soft. See the notebook for each design choice.

## Train, resume, evaluate

Reproduce the supplied training configuration:

```bash
python train.py --config configs/tictactoe.json --iterations 12 --output runs/my_tictactoe
```

Each completed iteration writes:

| File | Purpose |
| --- | --- |
| `model.pt` | Compact inference weights, game, architecture and metadata |
| `training.pt` | Weights, optimizer, replay buffer, RNG states, history and iteration |
| `history.json` | Human-readable loss and self-play outcome history |

Resume the supplied full training state for another six iterations:

```bash
python train.py --resume checkpoints/tictactoe_training.pt --iterations 6 --output runs/continued
python play.py --checkpoint runs/continued/model.pt
```

`--iterations` means **additional** iterations. A resumed checkpoint restores its original config; omit `--config` when using `--resume`. Training saves at iteration boundaries, so an interrupted unfinished iteration must be repeated from the last saved state. Changing the output directory leaves the original checkpoint intact. Use distinct output folders for experiments you want to retain.

```bash
python evaluate.py --checkpoint checkpoints/tictactoe.pt --opponent minimax --games 100 --simulations 64
python evaluate.py --checkpoint checkpoints/tictactoe.pt --agent policy --opponent random --games 100
python tools/benchmark.py
```

Counts are reported by seat, with score `(wins + 0.5 * draws) / games`. A conservative Hoeffding interval describes finite-game sampling uncertainty under this matchup setup. Relative Elo is a score transformation for that opponent, not a calibrated rating; it is omitted at scores 0 and 1. Equal simulation budgets do not mean equal compute or latency.

## Starter results

The bundled model used seed 7, 12 iterations, 32 games per iteration, 64 simulations per self-play move and 80 training steps per iteration: **384 self-play games and 960 gradient updates**. It was evaluated as the final checkpoint, without using evaluation scores to select it.

All rows below use 100 evaluation games, with 50 in each seat and evaluation seed 20000. Search agents have 64 simulations per move.

| Agent | Opponent | Wins | Draws | Losses | Score |
| --- | --- | ---: | ---: | ---: | ---: |
| Untrained network only | Random | 68 | 9 | 23 | 72.5% |
| Trained network only | Random | 94 | 4 | 2 | 96.0% |
| Untrained network + PUCT | Perfect minimax | 0 | 76 | 24 | 38.0% |
| Trained network + PUCT | Perfect minimax | 0 | 94 | 6 | 47.0% |
| Trained network only | Perfect minimax | 0 | 86 | 14 | 43.0% |
| Classical UCT | Perfect minimax | 0 | 71 | 29 | 35.5% |
| Trained network + PUCT | Random | 92 | 8 | 0 | 96.0% |

An optimal Tic-Tac-Toe opponent cannot be beaten: a perfect match record against it would score 50% through draws. The six observed losses show that this starter is **not optimal**. These results show improvement in this one seeded experiment, not a guarantee over other seeds or all positions. Raw counts, uncertainty bounds and timings are in [benchmarks/arena.json](benchmarks/arena.json). The shorter notebook experiment has its own results and checkpoint.

## Othello extension

The shared engine supports the standard 8×8 setup and a 6×6 learning variant. A game ends when neither player can place a disc, even with empty squares. A player must pass if only the opponent has a move. More discs wins; a tie is a draw.

```bash
python train.py --config configs/othello6.json --iterations 12 --output runs/othello6
python play.py --checkpoint runs/othello6/model.pt
python evaluate.py --checkpoint runs/othello6/model.pt --opponent minimax --games 40
```

This is a starting experiment, not a claim that twelve iterations produces a strong Othello agent. Longer games and larger branching factors make Othello more expensive and data-hungry than Tic-Tac-Toe. The minimax comparison is depth 3, not perfect play. The test suite runs the full self-play/training path for both board sizes; the notebook performs a small 6×6 smoke run. The 8×8 configuration is `configs/othello8.json`.

To add another game, implement `Game` in `games/base.py`, register it in `make_game`, choose an action encoding and train a matching model. This interface assumes deterministic, alternating-turn, two-player, zero-sum, perfect-information games. Poker requires a different treatment of hidden information.

## Source map

| Location | What to read |
| --- | --- |
| `mini_alphazero/games/` | Immutable states, encoding, Tic-Tac-Toe and Othello |
| `mini_alphazero/agents/` | UCT/PUCT, rollouts, random and minimax baselines |
| `mini_alphazero/models/` | Policy/value network, inference, checkpoint IO |
| `mini_alphazero/training/` | Replay examples, symmetry, self-play and optimization |
| `mini_alphazero/evaluation/` | Balanced-seat arena and metrics |
| `mini_alphazero/notebook_board.py` | Interactive Jupyter board |
| `mini_alphazero/web/` | Local HTTP app and browser interface |
| `configs/` | Explicit training settings for all three board sizes |
| `checkpoints/` | Supplied inference weights, resumable state and history |
| `tests/` | Rules, search, learning, resume and app-state checks |
| `tools/` | Notebook generator, notebook validator, benchmarks and optional browser check |
| `benchmarks/` | Recorded evaluation and validation evidence |

## Verification and reproducibility

```bash
python -m pytest -q
python tools/validate_notebook.py --write-outputs
```

The notebook validator executes every cell in a fresh IPython process twice: once inside the project and once from a standalone directory. The standalone worker blocks imports of `mini_alphazero` and its submodules, simulating an uninstalled project even when an editable or wheel installation is present; other notebook dependencies remain available. The project worker keeps imports enabled for the package cross-check. It validates notebook schema and exercises the widget's move, inspect and reset callbacks. It does **not** claim to test the full Jupyter server or kernel transport. Browser UI checks use Playwright on desktop and mobile viewports.

Optional browser verification:

```bash
python -m pip install playwright
python -m playwright install chromium
python tools/validate_browser.py
```

After editing source definitions, regenerate the notebook with `python tools/build_notebook.py`, then rerun its validator to populate fresh outputs. Regeneration overwrites the notebook, so retain your personal lesson edits separately.

The tested stack is Python 3.12.14, PyTorch 2.15.0+cpu and NumPy 2.3.5. PyTorch weights load through explicit `weights_only=True` and state dictionaries. Only load checkpoints from sources you trust. Floating-point or random initialization details can vary across versions and platforms; the resume test checks exact continuation on the same stack.

## References

- Silver et al., [Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm](https://arxiv.org/abs/1712.01815).
- [PyTorch model saving/loading tutorial](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).
- [PyTorch installation guide](https://pytorch.org/get-started/locally/).

Original educational implementation, inspired by the algorithmic ideas above. Code and supplied model artifacts are available under the included MIT license.

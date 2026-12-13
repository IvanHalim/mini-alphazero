"""Build a self-contained lesson from the project's actual, readable definitions."""
import ast
import argparse
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]
cells=[]


def markdown(text):
    cells.append({'cell_type':'markdown','id':f'lesson-{len(cells):03}', 'metadata':{},
                  'source':textwrap.dedent(text).strip()+'\n'})


def code(text):
    cells.append({'cell_type':'code','id':f'code-{len(cells):03}','metadata':{},
                  'execution_count':None,'outputs':[], 'source':textwrap.dedent(text).strip()+'\n'})


def definitions(module,*names):
    source=(ROOT/'mini_alphazero'/f'{module}.py').read_text()
    lines=source.splitlines()
    found={n.name:n for n in ast.parse(source).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    result=[]
    for name in names:
        node=found[name]
        start=min([node.lineno]+[d.lineno for d in node.decorator_list])
        result.append('\n'.join(lines[start-1:node.end_lineno]))
    return '\n\n'.join(result)


markdown('''
# Build Mini-AlphaZero, step by step
### A small laboratory for neural networks, Monte Carlo tree search and reinforcement learning

**Our goal:** build a game-playing program that improves its own move suggestions by searching,
plays both sides to collect examples, and trains a neural network from those examples.
We begin with Tic-Tac-Toe, where an exact minimax opponent lets us check our work. Then we
reuse the same search and training code for 6×6 and 8×8 Othello.

This notebook is a **build-along**. The actual rules, MCTS, neural network, self-play loop,
loss, checkpoints, arena and interactive board are defined in cells below. It works without
the companion source folder or a downloaded model. The companion project contains these same
definitions organized into modules, plus a browser application and a measured starter checkpoint.

This is an educational AlphaZero-style implementation, using a small fully connected network,
one CPU process and hundreds of games. It is not a reproduction of DeepMind's scale or strength.
It has no LLM, prompt-engineering step, human game dataset or minimax teacher in training.

**Learning route:** rules → perfect baseline → rollout MCTS → policy/value network → PUCT →
self-play → replay and optimization → evaluation → checkpoints → a playable board → Othello.

**Run it:** Python 3.10 or later; install the packages below, choose this environment's kernel,
then use **Restart Kernel and Run All**. The default training experiment is deliberately small.
Runtime depends on your CPU. Outputs and your model go to `notebook_output/mini_alphazero/`.
Training is real, so changing seeds or library versions can change the numerical results.
''')
markdown('''
## 1. Prepare the environment

In a terminal, create an environment and install the project as described in the README.
For this standalone notebook, install `torch`, `numpy`, `matplotlib`, `notebook` and `ipywidgets`.
Use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/)
for your platform. On Linux or Windows, a CPU-only install can use:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy matplotlib notebook ipywidgets
python -m notebook
```

On macOS, use `python -m pip install torch` instead of the CPU index command. No GPU or API key
is needed. Package installation is an explicit setup step; this notebook does not install
anything or download a model when you run all cells.
''')
code('''
from collections import deque
from dataclasses import dataclass, field, asdict, replace
from functools import lru_cache
from pathlib import Path
from typing import Protocol
import io
import json
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib.pyplot as plt
from IPython.display import display, HTML, SVG

torch.set_num_threads(1)  # Tiny CPU operations often cost more with many threads.
torch.manual_seed(7)
rng = np.random.default_rng(7)
OUTPUT = Path('notebook_output/mini_alphazero')
OUTPUT.mkdir(parents=True, exist_ok=True)
print('PyTorch:', torch.__version__, '| NumPy:', np.__version__)
print('Outputs:', OUTPUT.resolve())
''')
markdown('''
## 2. Give all games the same contract

A `State` contains an immutable flat board and `to_play`, either +1 or −1. Actions are zero-based
square indices: on a 3×3 board, action 5 means row 2, column 3. A game supplies legal actions,
the next state, and a terminal result.

**The convention to remember:** `terminal_value(state)` returns the result for the player
whose turn it is in that state. `None` means the game continues. A numerical zero means a
finished draw. Never test terminal status with `if value:` because a draw is falsy.

Each move switches players, including an Othello pass. This makes negamax and MCTS backups
consistent: your opponent's +1 is your −1.
''')
code(definitions('games/base','State','Game','encode'))
code(definitions('games/tictactoe','TicTacToe'))
code('''
game = TicTacToe()
state = game.initial_state()
for action in [0, 3, 1, 4, 2]:
    state = game.next_state(state, action)
print(np.array(state.board).reshape(3, 3))
print('Player to move:', state.to_play)
print('Result for that player:', game.terminal_value(state))
assert state.to_play == -1 and game.terminal_value(state) == -1
assert game.legal_actions(state) == ()
''')
markdown('''
X just completed the top row. The stored player is now O, so the result is **−1**.
The absolute winner is `terminal_value * to_play`, which equals +1 here.

**Try it:** change the action sequence to a draw. Confirm that the terminal value is `0.0`,
not `None`. Then try to play on an occupied square: it should raise a `ValueError`.
''')
markdown('''
## 3. See the state and the current player's input

The neural network receives two occupancy planes: our pieces and their pieces. The meaning
of a plane stays the same after changing sides. We do not supply minimax scores or hand-coded
winning-move features. Empty squares are zero in both planes.
''')
code('''
def show_figure(fig, name):
    stream = io.StringIO()
    fig.savefig(stream, format='svg', bbox_inches='tight')
    (OUTPUT / f'{name}.svg').write_text(stream.getvalue())
    display(SVG(stream.getvalue()))
    plt.close(fig)

def draw_board(game, state, ax, title='Position'):
    board = np.asarray(state.board).reshape(game.size, game.size)
    ax.imshow(np.zeros_like(board), cmap='Greens', vmin=0, vmax=1)
    for row in range(game.size):
        for col in range(game.size):
            piece = board[row, col]
            text = ('X' if piece == 1 else 'O') if piece else str(row*game.size+col)
            ax.text(col, row, text, ha='center', va='center',
                    fontsize=17 if piece else 10, color='#17342f' if piece else '#788878')
    ax.set_xticks(np.arange(-0.5, game.size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, game.size, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=3)
    ax.tick_params(which='both', bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.set_title(title)

example_state = State((1, 0, 0, 0, -1, 0, 0, 0, 1), -1)
planes = encode(game, example_state)
fig, axes = plt.subplots(1, 3, figsize=(9, 2.7))
draw_board(game, example_state, axes[0], 'O to move')
for i, name in enumerate(['Our pieces (O)', 'Their pieces (X)']):
    axes[i+1].imshow(planes[i], cmap='Greens', vmin=0, vmax=1)
    axes[i+1].set_title(name)
    axes[i+1].set_xticks([]); axes[i+1].set_yticks([])
show_figure(fig, '01_representation')
assert planes.shape == (2, 3, 3)
''')
markdown('''
## 4. Build honest baselines

Random play establishes a low baseline. For Tic-Tac-Toe, negamax can search to the end of every
branch, so `MinimaxAgent.exact` is an optimal opponent. Memoization reuses repeated states.
With optimal play, the empty board evaluates to a draw.

The same agent also contains depth-limited alpha-beta search for Othello, with a small
corners/mobility/disc heuristic. That heuristic belongs **only to the comparison agent**;
the self-play learner does not use it. The Othello baseline is not claimed to be perfect.
''')
code(definitions('agents/baselines','RandomAgent','exact_value','MinimaxAgent'))
code('''
oracle = MinimaxAgent(game)
print('Exact opening value:', oracle.exact(game.initial_state()))
tactic = State((1, 1, 0, -1, -1, 0, 0, 0, 0), 1)
assert oracle.exact(game.initial_state()) == 0
assert oracle.choose(tactic) == 2
print('Winning action in the example:', oracle.choose(tactic))
''')
markdown('''
## 5. Store a search tree

Each node stores a position, visit count `N`, accumulated value `W`, and its move prior `P`.
Its mean is `W/N`. A child reports values from **the child's player**, so its parent compares
`Q = -child.mean_value`. Unvisited children initially have Q = 0.

The root's visit counts will become a probability distribution. Temperature 1 normalizes
counts; temperature 0 selects a most-visited move, breaking ties with a seeded generator.
Illegal actions retain zero mass. The log-domain calculation handles very small temperatures.
''')
code(definitions('agents/mcts','Node','SearchResult','visit_policy'))
code('''
counts = np.array([0, 4, 12, 0, 0, 0, 0, 0, 0])
print('Temperature 1:', visit_policy(counts, (1, 2), 1, rng))
print('Temperature 0:', visit_policy(counts, (1, 2), 0, rng))
assert np.isclose(visit_policy(counts, (1, 2), 1, rng).sum(), 1)
''')
markdown('''
## 6. Start without a neural network: random rollouts

A rollout plays randomly until the game ends. Its result estimates the starting position's
value. It can be noisy: one lucky continuation is not a proof that a move is good.

The rollout evaluator returns uniform priors and a sampled outcome. Converting the terminal
result back to the rollout's starting player is essential; otherwise the result depends on
whether the game lasted an odd or even number of moves.
''')
code(definitions('agents/mcts','RolloutEvaluator'))
markdown('''
## 7. Implement selection, expansion, evaluation and backup

Our `MCTS` class supports two selection rules:

- **UCT:** explore every unvisited child first; later use `Q + c * sqrt(log(N_parent) / N_child)`.
- **PUCT:** use learned priors with `Q + c * P * sqrt(N_parent) / (1 + N_child)`.

Every simulation descends to an unexpanded or terminal node, evaluates it, then backs the
value up. Expansion creates legal children; the next simulation decides which one to visit.
At each step of backup the sign changes. Terminal results come from the rules, bypassing
the neural network. The root is expanded before counting the configured simulations, so its
children's visits sum exactly to the simulation budget.

Read `select`, then the loop in `search`. The remainder validates inputs and packages useful
root statistics. Dirichlet root noise is implemented here but disabled for normal play.
''')
code(definitions('agents/mcts','MCTS'))
markdown('''
### Work through one PUCT simulation

O is to move on `X X . / O . X / . O .`. For this arithmetic exercise give actions 2 and 8
priors of ¾ and ¼. The other legal edges have zero prior and zero visits. O has searched this
root nine times. The X-to-move children have (visits, value sum) of (6, +1.5) and (3, −1.5).

**Exercise.** Which edge does the next simulation follow with $c=1.5$? Which action would the
agent play if evaluation stopped now? Compute the two exploration bonuses and the two parent Qs.
''')
code('''
trace = State((1, 1, 0, -1, 0, 1, 0, -1, 0), -1)
root = Node(trace, visits=9, value_sum=0.)
a = Node(game.next_state(trace, 2), prior=.75, visits=6, value_sum=1.5)
b = Node(game.next_state(trace, 8), prior=.25, visits=3, value_sum=-1.5)
root.children = {2: a, 8: b}
for move in (4, 6):
    root.children[move] = Node(game.next_state(trace, move), prior=0.)
for action, child in root.children.items():
    q = -child.mean_value
    bonus = 1.5 * child.prior * math.sqrt(root.visits) / (1 + child.visits)
    print(f'Action {action}: parent Q {q:+.3f}, bonus {bonus:.3f}, score {q + bonus:.3f}')
assert MCTS(game, None).select(root) is b       # 0.78125 beats about 0.23214
assert max(root.children, key=lambda m: root.children[m].visits) == 2

# Suppose X now takes 2 in branch B. O is to move on a finished board.
leaf = Node(game.next_state(b.state, 2))
v = game.terminal_value(leaf.state)
assert v == -1 and leaf.state.to_play == -1
for node in (leaf, b, root):
    node.visits += 1
    node.value_sum += v
    v = -v
assert (leaf.value_sum, b.value_sum, root.value_sum) == (-1., -.5, -1.)
assert -b.mean_value == .125
counts = np.zeros(9, dtype=int)
for action, node in root.children.items():
    counts[action] = node.visits
target = visit_policy(counts, tuple(root.children), 1., rng)
np.testing.assert_allclose(target[[2, 8]], [.6, .4])
assert int(visit_policy(counts, tuple(root.children), 0., rng).argmax()) == 2
print('Training target:', target, '| Greedy evaluation move: 2')
''')
markdown('''
Search followed 8 to gather information. X's winning reply reduced O's estimate of that
edge from +0.5 to +0.125. The visit target still assigns 40% to action 8. In early self-play
O can sample that action. In late self-play O chooses 2 and stores the same target. At
evaluation the tree starts with its original network priors and uses greedy visit selection.
''')
code('''
rollout_rng = np.random.default_rng(10)
uct = MCTS(game, RolloutEvaluator(game, rollout_rng), simulations=128,
           c=math.sqrt(2), mode='uct', rng=rollout_rng)
classical = uct.search(tactic, temperature=1)
print('Classical visits:', classical.visits)
print('Action 2 Q:', classical.q_values[2])
assert classical.visits.sum() == 128
assert classical.visits.argmax() == 2
assert classical.q_values[2] == 1
''')
markdown('''
**Trace the sign:** after X plays action 2, the child is an O-to-move terminal loss, value −1.
The child's mean is −1, the parent's action Q is +1, and the root accumulates +1 for that
simulation. If the two values have the same sign, something is wrong.

**Try it:** lower the budget to 8 and try several seeds. Then compare 32, 128 and 512
simulations. More search usually helps, but sampled rollouts and finite budgets do not prove
optimal play.
''')
markdown('''
## 8. Add a policy/value neural network

A small multilayer perceptron is enough to expose the ideas. Two ReLU layers share features.
The policy head produces one **logit** per action; the value head applies `tanh` to constrain
its result to [−1, 1]. Later, a convolutional or residual trunk is a natural extension.

For Tic-Tac-Toe the network maps `(batch, 2, 3, 3)` to `(batch, 9)` policy logits and `(batch,)`
values. Othello needs one additional policy slot for pass. A different board size requires
a separately constructed and trained network.
''')
code(definitions('models/network','PolicyValueNet'))
code('''
torch.manual_seed(7)
untrained_model = PolicyValueNet(game.size, game.action_size, hidden=64)
logits, values = untrained_model(torch.from_numpy(encode(game, tactic)).unsqueeze(0))
print('Logits shape:', tuple(logits.shape), '| Values shape:', tuple(values.shape))
print('Trainable parameters:', sum(p.numel() for p in untrained_model.parameters()))
assert logits.shape == (1, 9) and values.shape == (1,)
''')
markdown('''
## 9. Convert predictions into legal move priors

Softmax converts logits to weights. At inference we restrict this distribution to legal
actions, avoiding occupied squares and illegal passes. Subtracting the largest legal logit
keeps exponentiation numerically stable.

`NeuralEvaluator` turns off gradients and caches predictions while weights are fixed.
**Discard or clear this cache after training**; stale values would make the search use an
older model. `PolicyAgent` chooses directly from the network, which lets us distinguish
what the network learned from what MCTS discovers at decision time.
''')
code(definitions('models/network','NeuralEvaluator','PolicyAgent'))
code('''
prediction = NeuralEvaluator(game, untrained_model)
priors, value = prediction(tactic)
print('Legal priors:', np.round(priors, 3))
print('Untrained value:', round(value, 3))
assert priors[0] == 0 and np.isclose(priors.sum(), 1)
neural_search = MCTS(game, prediction, simulations=64, seed=10)
before_search = neural_search.search(tactic, temperature=1)
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.bar(np.arange(9)-0.18, priors, width=0.36, label='Network prior')
ax.bar(np.arange(9)+0.18, before_search.policy, width=0.36, label='Search visits / total')
ax.set(xlabel='Action', ylabel='Probability', title='Search can improve even an untrained prior')
ax.legend()
show_figure(fig, '02_prior_vs_search')
''')
markdown('''
## 10. Define the experiment, not just the algorithm

The configuration records the seed, search budget, replay capacity, training steps and
exploration settings. These affect both results and runtime. CPU execution and one thread
keep this small experiment easy to reproduce on the same software stack.

The notebook will run **6 iterations × 24 self-play games**, with 48 simulations per move.
The companion starter checkpoint used a separate, longer 12 × 32 game run at 64 simulations.
Do not expect the notebook experiment and the supplied checkpoint to have identical scores.
''')
code(definitions('training/trainer','TrainConfig','Example'))
markdown('''
## 11. Turn self-play into targets

For each visited state, save its search policy. After the game ends, label every state with
the eventual outcome from that state's player's perspective. Winners receive +1, losers −1,
and both sides of a draw receive 0.

During self-play, Dirichlet noise perturbs only the root's priors. Early moves are sampled;
later moves choose a most-visited action. This implementation always stores **normalized
visits** as the policy target, even when the action sampler has cooled to temperature 0.
That explicit simplification keeps the targets informative. Evaluation uses neither noise
nor temperature-based action sampling.
''')
code(definitions('training/trainer','self_play'))
code('''
config = TrainConfig(games_per_iteration=24, simulations=48, steps_per_iteration=50,
                     batch_size=64, seed=7)
episode = self_play(game, NeuralEvaluator(game, untrained_model), config,
                    np.random.default_rng(99))
print('Positions in one episode:', len(episode))
print('Player, final target:', [(e.state.to_play, e.value) for e in episode])
for previous, current in zip(episode, episode[1:]):
    assert previous.value == -current.value
assert all(np.isclose(sum(e.policy), 1) for e in episode)
''')
markdown('''
**Exercise.** Follow the actual moves 0, 3, 1, 4, 2 from the empty board. Assign a label to
each of the five states collected before taking an action. Repeat for a nine-ply draw.
The learner can assign these labels only after seeing the terminal board.
''')
code('''
for moves, expected in [([0, 3, 1, 4, 2], [1, -1, 1, -1, 1]),
                        ([0, 1, 2, 4, 3, 5, 7, 6, 8], [0] * 9)]:
    s, players = game.initial_state(), []
    for action in moves:
        players.append(s.to_play)
        s = game.next_state(s, action)
    winner = game.terminal_value(s) * s.to_play
    labels = [int(winner * p) for p in players]
    assert labels == expected
    print('Moves', moves, 'give value targets', labels)
''')
markdown('''
## 12. Reuse experience and respect symmetry

A replay buffer mixes earlier and recent positions. Each training batch samples from it
with replacement. A bounded buffer eventually drops older examples, whose search policies
came from earlier networks.

Tic-Tac-Toe and Othello continuation rules are invariant under board rotations and reflections.
Some transforms rotate the colors of the standard Othello opening into a different arrangement.
The transformed position still obeys the same capture and scoring rules. We transform
both the occupancy planes **and the spatial policy target** together. The value stays the
same; an Othello pass is still a pass. This is an educational augmentation choice for these
games, not a claim that every game supports the same symmetries.
''')
code(definitions('training/trainer','augment_example'))
code('''
augmented_x, augmented_pi, augmented_z = augment_example(game, episode[0], symmetry=5)
assert augmented_x.shape == (2, 3, 3)
assert np.isclose(augmented_pi.sum(), 1)
assert augmented_z == episode[0].value
print('Augmented policy grid:')
print(np.round(augmented_pi.reshape(3, 3), 2))
''')
markdown('''
## 13. Train both heads

The policy loss is cross entropy against the MCTS visit distribution. The value loss is
mean squared error against the final outcome. Adam applies L2 weight decay; gradient clipping
limits large updates. The displayed loss records the two data terms, excluding the separate
weight-decay contribution.

Training uses softmax over the **full action space**, so placing probability on illegal
actions is penalized. Inference still masks illegal actions for reliable play. We do not
train on minimax labels or on the evaluation matches.

The important sequence is: clear gradients → compute gradients with `backward()` → update
parameters with `step()`. A useful diagnostic is whether a fixed tiny batch can be overfit;
the test suite checks this independently of self-play.
''')
code(definitions('training/trainer','training_step'))
markdown('''
**Exercise.** Consider a three-action policy head with logits $(\\log 2,0,0)$, visit counts
$(3,1,0)$ and an occupied third square. The value head predicts −0.25 and its target is −1.
Compute both losses and the gradient on the illegal logit. For inference, also compute the
prior after masking that third square.
''')
code('''
tiny_logits = torch.tensor([math.log(2), 0., 0.], requires_grad=True)
tiny_v = torch.tensor(-.25, requires_grad=True)
tiny_pi = torch.tensor([.75, .25, 0.])
probabilities = tiny_logits.softmax(0)
terms = -tiny_pi * tiny_logits.log_softmax(0)
mse = (tiny_v - (-1.)) ** 2
(terms.sum() + mse).backward()
np.testing.assert_allclose(probabilities.detach(), [.5, .25, .25])
np.testing.assert_allclose(terms.sum().item(), .75 * math.log(2) + .25 * math.log(4))
assert mse.item() == .5625 and tiny_v.grad.item() == 1.5
np.testing.assert_allclose(tiny_logits.grad, [-.25, 0., .25])
np.testing.assert_allclose(tiny_logits[:2].softmax(0).detach(), [2/3, 1/3])
print('Policy contributions:', terms.detach().numpy(), '| CE:', terms.sum().item())
print('Value squared error:', mse.item(), '| Total data loss:', (terms.sum() + mse).item())
print('Gradient on logits:', tiny_logits.grad.numpy())
''')
markdown('''
## 14. Save models and resume full training

An inference checkpoint contains model weights, game identity, architecture size and metadata.
A resumable training checkpoint additionally includes optimizer state, replay examples,
history and random-generator states. Saving only weights would not resume the same run.

The implementation uses state dictionaries, explicit `weights_only=True` loading and atomic
file replacement. Use checkpoints you trust. Resume consistency is tested at iteration
boundaries on the same CPU/software setup; bitwise results across platforms are not promised.
''')
code(definitions('models/network','atomic_save','save_model'))
markdown('''
We will introduce the Othello class shortly. For now, this factory has a Tic-Tac-Toe branch;
the other branches become usable as soon as the class is defined. No package import is needed.
''')
factory=definitions('games/base','make_game').replace('    from .tictactoe import TicTacToe\n','').replace('    from .othello import Othello\n','')
code(factory+'\n\n'+definitions('models/network','load_model'))
code(definitions('training/trainer','Trainer'))
markdown('''
## 15. Run the complete learning loop

For each iteration: generate games with fixed network weights; append their targets to the
buffer; train for several batches; save the model, history and full training state. The next
iteration constructs a fresh evaluator so its prediction cache matches the updated weights.

`ITERATIONS` is the main time knob. Use 1 for a smoke test. The default below runs 6; a longer
experiment can use the project's `train.py`. The final model is evaluated as-is; no evaluation
result is used to pick a preferred checkpoint.
''')
code('''
ITERATIONS = 6
trainer = Trainer(config)
started = time.perf_counter()
history = trainer.run(ITERATIONS, OUTPUT / 'training', verbose=True)
elapsed = time.perf_counter() - started
trained_model = trainer.model
print(f'Finished {ITERATIONS * config.games_per_iteration} self-play games in {elapsed:.1f}s.')
assert len(trainer.buffer) > 0
assert trainer.iteration == ITERATIONS
''')
code('''
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
steps = [r['iteration'] for r in history]
axes[0].plot(steps, [r['policy_loss'] for r in history], marker='o', label='Policy')
axes[0].plot(steps, [r['value_loss'] for r in history], marker='o', label='Value')
axes[0].set(xlabel='Iteration', ylabel='Mean training loss', title='Learning signals')
axes[0].legend()
axes[1].plot(steps, [r['draws'] / config.games_per_iteration for r in history], marker='o')
axes[1].set(xlabel='Iteration', ylabel='Self-play draw fraction', ylim=(0, 1), title='Self-play outcomes')
show_figure(fig, '03_training')
''')
markdown('''
Losses need not decrease monotonically: the buffer and its targets change over time. Likewise,
a higher self-play draw rate can mean improved defense, but two weak agents can also draw.
These curves are diagnostics, not a replacement for external opponents.
''')
markdown('''
## 16. Build an evaluation arena

The arena alternates first and second player. Each game uses independent seeded agent
instances. A match score is `(wins + 0.5 * draws) / games`; the report includes counts by seat.
Perfect minimax cannot be beaten in Tic-Tac-Toe, so avoiding losses is the meaningful target.

We include a conservative 95% Hoeffding interval for bounded scores under independent game
randomness. It describes this matchup setup, not uncertainty across training seeds or all
possible positions. The optional relative-Elo transformation is descriptive, not a calibrated
rating; it is undefined when the observed score is exactly 0 or 1.
''')
code(definitions('evaluation/arena','play_match','arena'))
code(definitions('factory','make_agent'))
code('''
evaluation_rows = []
for label, model, kind, opponent in [
    ('Before: network only', untrained_model, 'policy', 'random'),
    ('After: network only', trained_model, 'policy', 'random'),
    ('Before: network + MCTS', untrained_model, 'neural', 'minimax'),
    ('After: network + MCTS', trained_model, 'neural', 'minimax'),
]:
    result = arena(game,
                   lambda seed: make_agent(game, kind, seed, 64, model),
                   lambda seed: make_agent(game, opponent, seed, 64),
                   games=40, seed=40000)
    result.update(agent=label, opponent=opponent)
    evaluation_rows.append(result)
    print(f"{label} vs {opponent}: {result['wins']}W / {result['draws']}D / "
          f"{result['losses']}L; score {result['score']:.3f}")
(OUTPUT / 'evaluation.json').write_text(json.dumps(evaluation_rows, indent=2) + '\\n')
''')
code('''
fig, ax = plt.subplots(figsize=(9, 3.4))
names = [r['agent'] + '\\nvs ' + r['opponent'] for r in evaluation_rows]
scores = np.array([r['score'] for r in evaluation_rows])
lower = np.array([r['score_95pct_hoeffding'][0] for r in evaluation_rows])
upper = np.array([r['score_95pct_hoeffding'][1] for r in evaluation_rows])
ax.barh(names, scores, color=['#a1b4a4', '#286e58', '#a1b4a4', '#286e58'])
ax.errorbar(scores, range(len(scores)), xerr=np.vstack((scores-lower, upper-scores)),
            fmt='none', ecolor='#17342f', capsize=3)
ax.set(xlim=(0, 1), xlabel='Match score (draw = 0.5)', title='A small independent evaluation')
ax.invert_yaxis()
show_figure(fig, '04_evaluation')
''')
markdown('''
### Find a mistake an opponent might never expose

Represent X and O as two nine-bit integers. A winning mask must be completely contained in
one player's mask. Stop at the first win or full board. For each free square save the negative
of the child's exact value. Taking the maximum assigns the mover's value to the parent.
The implementation below only converts its masks into a `State` when it has a solved position.

Give each distinct, reachable, unfinished board one vote, including rotated versions. Credit
every move with the highest attainable outcome. On a forced loss every legal action has value
−1. The exact value is the outcome under optimal continuation. A self-play label records the
outcome of the continuation the agents actually played.
''')
code(definitions('evaluation/exact','SolvedPosition','has_line','solved_positions'))
code('''
positions = solved_positions()
assert len(positions) == 4520 and positions[0].optimal_actions == tuple(range(9))
assert sum(p.value == -1 for p in positions) == 632

def examine_policy(model):
    predictor = NeuralEvaluator(game, model)
    rows, errors = [], []
    for p in positions:
        decision = PolicyAgent(predictor, np.random.default_rng([90000, p.key])).choose(p.state)
        prediction = predictor(p.state)[1]
        chosen_value = p.action_values[decision]
        rows.append((p.ply, chosen_value == p.value, abs(prediction - p.value)))
        if chosen_value < p.value:
            errors.append((p, decision))
    return np.array(rows), errors

before, old_errors = examine_policy(untrained_model)
after, new_errors = examine_policy(trained_model)
for label, data, errors in [('Before', before, old_errors), ('After', after, new_errors)]:
    changes = {(v, w): sum(p.value == v and p.action_values[a] == w for p, a in errors)
               for v, w in [(1, 0), (1, -1), (0, -1)]}
    assert sum(changes.values()) == len(errors)
    print(label, 'optimal decisions', int(data[:, 1].sum()), '/ 4520',
          '| value MAE', round(data[:, 2].mean(), 3), '| downgrades', changes)
''')
markdown('''
**Exercise.** Look for a drawable board where the trained policy loses against perfect
continuation. Identify every safe square. Predict whether a 64-simulation tree will repair the
error. The next cell takes the first such board in the fixed enumeration, prints its exact
action values, and runs a fresh tree. Compare the network's ranking with the visits and
the outcome attached to the most-visited action.
''')
code('''
p, action = next(((p, a) for p, a in new_errors if p.value == 0),
                 new_errors[0] if new_errors else (positions[0], 0))
inspection = MCTS(game, NeuralEvaluator(game, trained_model), 64,
                  rng=np.random.default_rng([90000, p.key])).search(p.state)
searched = int(inspection.policy.argmax())
print('Board', p.state.board, '| player', p.state.to_play, '| optimal moves', p.optimal_actions)
print('Exact action values', p.action_values, '| policy chose', action, '| search chose', searched,
      '| outcome after searched action', p.action_values[searched])
fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), layout='constrained')
draw_board(game, p.state, axes[0], 'Position under inspection')
axes[1].bar(np.arange(9)-.18, inspection.priors, .36, label='Prior')
axes[1].bar(np.arange(9)+.18, inspection.visits/64, .36, label='Visit share')
axes[1].set(xlabel='Action', ylabel='Probability', title='Same weights, 64 simulations')
axes[1].legend()
for data, label in [(before, 'Before'), (after, 'After')]:
    axes[2].plot(range(9), [data[data[:, 0] == ply, 1].mean() for ply in range(9)], 'o-', label=label)
axes[2].set(xlabel='Ply', ylabel='Optimal fraction', ylim=(0, 1.05), title='Network-only decisions')
axes[2].legend()
show_figure(fig, '06_exact_diagnostics')
''')
markdown('''
**Read this carefully:** comparisons within the same opponent are useful; scores against
different opponents are not directly interchangeable. Search strength and network strength
are separate. The notebook's small evaluation may be inconclusive, and a short run need not
beat every baseline. The supplied project's report includes 100-game matchups and the UCT
baseline, using a separate longer-trained model.

**Try it:** repeat with another training seed, increase the evaluation count, and keep a
record of all runs. For a fair speed comparison, also measure wall-clock time, not just the
number of simulations. Do not tune repeatedly on one test set and call it held out.
''')
markdown('''
## 17. Reload what we actually learned

We save a compact model and compare its reloaded prediction to the in-memory model. The full
training checkpoint created earlier can resume the replay and optimizer state. The extra
training step in the next cell is disabled by default so running the lesson does not silently
extend the experiment.
''')
code('''
model_path = OUTPUT / 'mini_alphazero_tictactoe.pt'
save_model(trained_model, game, model_path,
           {'iterations': trainer.iteration, 'config': asdict(config), 'trained_by': 'self-play'})
loaded_game, loaded_model, metadata = load_model(model_path)
expected = NeuralEvaluator(game, trained_model)(game.initial_state())
actual = NeuralEvaluator(loaded_game, loaded_model)(loaded_game.initial_state())
np.testing.assert_allclose(expected[0], actual[0])
assert abs(expected[1] - actual[1]) < 1e-7
resumed = Trainer.resume(OUTPUT / 'training' / 'training.pt')
assert resumed.iteration == trainer.iteration and len(resumed.buffer) == len(trainer.buffer)
print('Saved and reloaded:', model_path)
print('Resume point:', resumed.iteration, 'iterations;', len(resumed.buffer), 'replay examples')

RUN_EXTRA_ITERATION = False
if RUN_EXTRA_ITERATION:
    resumed.run(1, OUTPUT / 'continued_training')
''')
markdown('''
## 18. Turn the algorithm into an application

The board below is a small real application inside Jupyter. A button click asks the rules to
make your move, runs MCTS for the computer, and redraws the position. The view never rewrites
the board directly. The same immutable state remains the source of truth.

The inspection table reports the analyzed position's player, move priors, visit counts and Q
values. This exposes the algorithm's measurements; it does not invent a verbal rationale.
`ipywidgets` needs a live notebook kernel. Static notebook previews show the saved charts,
but cannot run interactive Python callbacks.
''')
code(definitions('notebook_board','NotebookBoard'))
code('''
notebook_game = NotebookBoard(game, loaded_model, simulations=64, human=1)
display(notebook_game.widget)
''')
markdown('''
**Try it:** take the second seat with `human=-1`; compare budgets of 8 and 128. Use
`notebook_game.inspect()` to request a search without playing a move. You can also call
`notebook_game.move(4)` programmatically, then `reset()`.

The companion browser app adds an Othello selector, undo, game history and a search heatmap.
Launch it from the extracted project with `python play.py`, then open
`http://127.0.0.1:8765`. Both interfaces call the same rules and search implementation.
''')
markdown('''
## 19. Extend the same engine to Othello

Othello adds directional captures and a pass action. A placement must bracket at least one
opponent disc with one of your own. A pass is legal only when you have no placement but the
opponent does. The game ends when neither player can place a disc, even if empty squares remain.
The result is the sign of the disc-count difference, not the margin itself.

The 8×8 board uses the familiar standard setup; 6×6 is a smaller learning variant with the
same capture and pass rules. The final action index, `size * size`, means pass. Search,
replay, optimization and the arena do not need new game-specific branches.
''')
code(definitions('games/othello','Othello'))
code('''
othello = make_game('othello6')
initial = othello.initial_state()
assert len(othello.legal_actions(initial)) == 4
pass_state = State((0, -1) + (1,) * 34, -1)
assert othello.legal_actions(pass_state) == (36,)
passed = othello.next_state(pass_state, 36)
finished = othello.next_state(passed, 0)
assert othello.terminal_value(finished) == -1  # White to move; all discs are black.
print('Opening actions:', othello.legal_actions(initial))
print('Forced pass action:', othello.legal_actions(pass_state))
fig, axes = plt.subplots(1, 2, figsize=(7, 3))
draw_board(othello, initial, axes[0], '6×6 Othello opening')
draw_board(othello, pass_state, axes[1], 'White must pass')
show_figure(fig, '05_othello')
''')
markdown('''
## 20. Verify the Othello learning path

One small training iteration below checks that the policy's extra pass slot, longer games,
outcome labels and optimizer work together. **This is a smoke test, not a strong Othello model.**
Two games exercise the pipeline. The companion study trained three 6×6 models for 192 games
each. At 24 simulations their final scores against random were 0.900, 0.900 and 0.875.
Against depth-2 minimax from the standard opening the same checkpoints scored 0.350, 0 and 0.
Each matchup used 30 games in each seat. The improvement report includes paired random openings.

For a longer experiment, use `configs/othello6.json` with the project CLI, compare against
depth-limited minimax, then consider 8×8. Both boards are tested in the source test suite.
There is no claim that the Tic-Tac-Toe model transfers its learned strategy to Othello.
''')
code('''
othello_config = TrainConfig(game='othello6', hidden=32, games_per_iteration=2,
                             simulations=8, steps_per_iteration=4, batch_size=16,
                             temperature_moves=12, seed=17)
othello_trainer = Trainer(othello_config)
othello_trainer.run(1, OUTPUT / 'othello_smoke', verbose=True)
o_logits, o_value = othello_trainer.model(torch.from_numpy(encode(othello, initial)).unsqueeze(0))
assert o_logits.shape == (1, 37)
assert len(othello_trainer.buffer) > 20
print('Othello training path works; this model is only a smoke-test artifact.')
''')
markdown('''
## 21. Check the lesson against the companion package

The notebook's definitions above are executable on their own. When run from the extracted
project folder, this optional cross-check compares rules and predictions with the packaged
implementation. In a standalone folder it simply reports that the package is absent.

The project tests additionally traverse all 5,478 reachable Tic-Tac-Toe states, check forced
passes, value-sign backups, augmentation, checkpoint round trips and exact split/resume
training. Running this notebook validates the learning narrative as well as the code paths.
''')
code('''
try:
    from mini_alphazero.games import TicTacToe as PackageTicTacToe
    from mini_alphazero.models import load_model as package_load_model
    from mini_alphazero.factory import make_agent as package_agent
except ModuleNotFoundError:
    print('Standalone notebook: all core definitions were built here.')
else:
    package_game = PackageTicTacToe()
    assert package_game.legal_actions(package_game.initial_state()) == game.legal_actions(game.initial_state())
    _, package_model, _ = package_load_model(model_path)
    x = torch.from_numpy(encode(game, tactic)).unsqueeze(0)
    with torch.inference_mode():
        for ours, packaged in zip(loaded_model(x), package_model(x)):
            torch.testing.assert_close(ours, packaged)
    pkg_search = package_agent(package_game, 'neural', 34, 32, package_model)
    ours = MCTS(game, NeuralEvaluator(game, loaded_model), 32, seed=34).search(tactic)
    from mini_alphazero.games import State as PackageState
    theirs = pkg_search.search(PackageState(tactic.board, tactic.to_play))
    np.testing.assert_array_equal(ours.visits, theirs.visits)
    np.testing.assert_allclose(ours.q_values, theirs.q_values)
    print('Package cross-check passed: rules, predictions, seeded visits and Q agree.')
''')
markdown('''
## 22. Experiments worth doing next

1. **Search budget:** hold weights fixed and compare 8, 32, 64 and 256 simulations. Measure both
   score and latency. Does a small network with more search beat a larger network with less?
2. **Ablation:** disable symmetry augmentation, or remove root noise. Repeat across seeds.
   Record every result so a lucky run does not become the conclusion.
3. **Architecture:** replace the shared MLP with a small convolutional trunk, preserving the
   policy/value interface. Compare parameter count, speed and match results.
4. **Othello:** train 6×6 for a longer fixed budget; evaluate in both seats against random,
   UCT and a specified minimax depth. Only then move to 8×8.
5. **Efficiency:** add inference batching, tree reuse or a transposition table. Test value
   perspective and cache invalidation carefully when sharing nodes or updating weights.

The earlier Gomoku work is a possible later game adapter. Perfect-information AlphaZero
search does not transfer directly to hidden-information poker; CFR addresses a different
problem. Keep that distinction visible when comparing your game-AI projects.

## References and implementation choices

- Silver et al., [Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning
  Algorithm](https://arxiv.org/abs/1712.01815): policy/value learning guided by tree search and self-play.
- [PyTorch: saving and loading models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html):
  state dictionaries, optimizer state and model evaluation mode.
- [PyTorch installation guide](https://pytorch.org/get-started/locally/).

This project uses a small MLP, no history planes, CPU-only sequential self-play, a rebuilt
tree per move, an explicit pass action, symmetry augmentation for these two games, and a simple
replay loop. It does not implement the original large residual architecture, distributed actors,
training scale, resignation logic or any claim of superhuman play.
''')

notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3 (ipykernel)',
            'language':'python','name':'python3'},'language_info':{'name':'python','version':'3.10'},
            'mini_alphazero':{'version':'0.1.0','self_contained':True}},'nbformat':4,'nbformat_minor':5}
path = ROOT / 'Build_Mini_AlphaZero_Step_by_Step.ipynb'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--check', action='store_true', help='Verify all saved lesson sources against the generator')
if parser.parse_args().check:
    saved = json.loads(path.read_text())['cells']
    if [(c['cell_type'], c['source']) for c in saved] != [(c['cell_type'], c['source']) for c in cells]:
        raise SystemExit('Lesson sources differ. Regenerate and execute the notebook.')
    print('All generated lesson definitions and exercises match the saved notebook.')
else:
    path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')
    print('Built',len(cells),'cells:',sum(c['cell_type']=='code' for c in cells),'code cells')

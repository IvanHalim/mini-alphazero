# Mini-AlphaZero improvement report

December 5, 2026 · Baseline commit `cf9a8e1` · Apple M1 MacBook Air, 16 GB RAM · Python 3.12.16, PyTorch 2.6.0, NumPy 2.5.5 · CPU, one PyTorch thread per process

Three independent Tic-Tac-Toe training runs improved network-only optimal decisions from a mean of **60.72% to 92.15%** on every reachable unfinished board. At 64 search simulations the corresponding change was **97.66% to 99.17%**. A perfect match record can hide a tactical error. Seed 19 drew all 60 final games against perfect minimax while its search still made 45 avoidable mistakes across the board census.

In 6×6 Othello, all three trained search agents improved against random. Results against depth-2 minimax varied substantially by seed and opening. The final standard-opening scores were 0.350, 0 and 0. On 50 four-ply openings, each played in both colors, they were 0.250, 0.170 and 0.155. All checkpoints, including the two standard-opening failures, are included. [Per-run evidence](evidence/) · [Cross-seed statistics](evidence/summary.json)

## What reproduced at the baseline

The checkout was clean and matched its local `origin/main` reference. The archived commit was tested separately from the edited source. It already had immutable game states in normal play, correct perspective changes, a working learning loop, full training checkpoints, a standalone notebook and a playable browser app.

| Baseline check | Observed result |
| --- | --- |
| Existing tests | 44 passed in 3.36 s. The previously saved count of 43 predated the standalone-import regression test. |
| Original checkpoint manifest | All three sizes and SHA-256 digests matched. |
| Original training from seed 7 | 12 × 32 games, 2,763 positions, 960 updates. Every integer history field matched. Maximum absolute loss difference was 2.69 × 10⁻⁸ or less, and maximum weight difference was 4.18 × 10⁻⁷ or less. The archived stack used different Torch and NumPy versions. |
| Original seven 100-game comparisons | All W/D/L counts, seat breakdowns and mean lengths matched at seed 20000. Trained PUCT drew 94 and lost 6 against perfect minimax. Initial PUCT drew 76 and lost 24. |
| Original evaluation CLI | At its default evaluation seed 10000, the starter PUCT drew 93 and lost 7 against minimax. The network alone went 90/8/2 against random. |
| Original notebook | Both fresh IPython workers executed 38 code cells, validated the schema and exercised the widget. Its four 40-game records reproduced as 30/3/7, 35/5/0, 0/30/10 and 0/39/1. |
| Original continuation | Six more iterations from the supplied state reached iteration 18 and 4,232 replay positions. |

The original evidence supported the seed-7 improvement claim. Variation across seeds, mistakes on positions the opponents seldom reach, and Othello strength remained open questions. Raw rerun records include timings, per-seat counts, notebook validation and the complete reproduced loss history. [Baseline reproduction](benchmarks/baseline_reproduction.json)

## Contracts and implementation

| Boundary | Behavior traced and tested |
| --- | --- |
| Rules → encoding | An immutable board is encoded as two planes for the mover's pieces and the opponent's. A terminal value is from the side that would move next. A finished draw returns zero. Othello pass changes the player on the same board. |
| Prediction → expansion | A stable softmax gives occupied cells and illegal pass zero probability. MCTS masks generic evaluator weights again and falls back to uniform legal priors on zero mass. A terminal leaf bypasses the evaluator. |
| Selection → backup | PUCT uses `Q + c P sqrt(max(1, Nparent)) / (1 + Nchild)`, with `Q = -child.mean_value`. Every traversed edge negates the backed-up value. The initial root expansion is outside the simulation budget, so root child visits sum to that budget. |
| Search → replay | Early self-play samples normalized visits, late self-play chooses a most-visited action. Both store the normalized visits. An example gets `terminal_value × terminal_player × example_player` after the game. |
| Replay → minibatch | Examples own their board and policy data. A replay draw returns fresh arrays, with all eight spatial permutations applied consistently to planes and policy. The Othello pass slot stays fixed. The Othello continuation rules admit all eight transforms, including transforms that change the color arrangement of the designated opening. |
| Minibatch → update | Full-action soft-target cross entropy plus value MSE, Adam weight decay and norm-5 gradient clipping. The tests compare analytic losses and gradients with PyTorch, and reject nonfinite gradients before an optimizer step. |
| Training → evaluation | Each training iteration builds a fresh predictor for its fixed weights. Search applies root noise to fresh child priors. Evaluation uses clean priors, greedy selection and separate seeded tie/rollout randomness. |

Three concrete failures justified changes. Dividing log counts before centering at a subnormal positive temperature produced a vector of NaNs. Summing finite evaluator weights of order 10³⁰⁸ could give all legal actions zero mass. A caller could overwrite a cached prior array or reassign a replay example's target. The fixes center before temperature scaling, rescale overflowing sums, make cached priors read-only and freeze/copy replay inputs. Focused regressions also cover a cold action with a soft target, wins by either player, draws, eight-direction captures, forced passes, and equality of optimizer/replay/RNG state after split training. [Search](mini_alphazero/agents/mcts.py) · [Training](mini_alphazero/training/trainer.py) · [Contract tests](tests/test_contracts.py)

The reference remains a sequential, fresh-tree search with a small MLP. Root Dirichlet exploration, full-action training softmax, zero Q for unvisited children and using normalized visits even on late moves are deliberate choices. The inference cache requires fixed weights. Call `clear()` or construct a new evaluator after updating an externally managed model.

## Exact Tic-Tac-Toe diagnostics

The independent solver uses two nine-bit masks, its own eight winning masks and a memoized negamax recurrence. It stops expanding at the first win or full board. Only the final conversion to the common state format uses a production game type. The new test compares the legality and exact value of **every action** with the rule-based minimax implementation. There are 5,478 reachable boards including terminals and **4,520 nonterminals**. Their exact outcomes for the mover are 2,836 wins, 1,052 draws and 632 losses. Only 3,191 contain a choice between different outcomes. [Solver](mini_alphazero/evaluation/exact.py) · [Independent cross-check](tests/test_exact.py)

Every orientation has equal weight. Each board gets a fresh RNG derived from seed 90000 and its bit masks. Policy and PUCT break ties using the normal agents. UCT also uses seeded rollouts. A move earns credit if it preserves the best attainable outcome, including ties among optimal moves. All 632 forced losses earn credit for every legal choice. The three downgrade columns exhaust the possible errors. MAE compares signed values with exact outcomes for the mover. [Diagnostic implementation](mini_alphazero/evaluation/diagnostics.py)

| Agent, seed 7 for neural rows | Optimal / 4,520 | Win → draw | Win → loss | Draw → loss | Network MAE | Search MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random, one seeded choice per board | 2,595 | 379 | 1,020 | 526 | — | — |
| Initial network | 2,930 | 352 | 804 | 434 | 0.781 | — |
| Trained starter network | 4,162 | 184 | 82 | 92 | 0.552 | — |
| Initial network + PUCT 64 | 4,419 | 24 | 20 | 57 | 0.781 | 0.149 |
| Rollout UCT 64 | 4,423 | 41 | 11 | 45 | — | 0.182 |
| Trained starter + PUCT 64 | 4,481 | 22 | 0 | 17 | 0.552 | 0.066 |
| Rule-based exact minimax | 4,520 | 0 | 0 | 0 | — | — |

The JSON includes RMSE, signed bias, optimal prior mass, the fraction correct where the choice matters, a digest of the selected actions and the first board in each error category. For the starter, search chose optimally on 3,152 of the 3,191 boards where a mistake was possible. [Baselines and starter diagnostics](evidence/baselines/) · [Seed-7 checkpoint diagnostics](evidence/tictactoe/standard/seed-7/evaluation.json)

| Starter PUCT 64 stratum | Positions | Optimal | Network MAE | Search MAE |
| --- | ---: | ---: | ---: | ---: |
| X / O to move | 2,423 / 2,097 | 2,404 / 2,077 | 0.481 / 0.634 | 0.062 / 0.070 |
| Early, plies 0–2 | 82 | 80 | 0.447 | 0.286 |
| Middle, plies 3–5 | 2,148 | 2,112 | 0.596 | 0.101 |
| Late, plies 6–8 | 2,290 | 2,289 | 0.514 | 0.025 |
| Can win immediately | 2,358 | 2,358 | 0.553 | 0.028 |
| Opponent threatens an immediate win | 1,484 | 1,484 | 0.603 | 0.076 |
| Neither side threatens an immediate win | 678 | 639 | 0.435 | 0.175 |

The tactic groups are exclusive in the displayed order. Facing an opponent threat includes positions with multiple threats and forced losses. All 39 remaining starter errors were in the last group. For example, after X opens at square 1, O can draw with 0, 2, 4 or 7. The starter gave 17 visits to 4 and 18 to 8. It played 8, allowing X to force a win. The notebook uses its own freshly trained model to find and plot a different drawable position that its policy spoils. [Starter failure boards](evidence/baselines/starter64.json)

## Learning, variability and ablations

The fixed standard schedule saves initialization and iterations 4, 8 and 12. Each Tic-Tac-Toe iteration uses 32 games, 64 simulations per move and 80 updates. Seeds 7, 19 and 41 each initialize a fresh model, optimizer, replay and self-play RNG. Evaluation runs separately. For each matchup, 60 games alternate seats using seed 60000 and independent per-game agent seeds. Both initialization and iteration 12 are evaluated at budgets 0, 16 and 64. The intermediate checkpoints use 0 and 16. Ablations keep both endpoints, share the initial comparison with the corresponding standard seed and evaluate final budgets 0 and 64.

| Configuration | Optimal fraction, mean ± seed SD | Raw value MAE | Search MAE | Match score vs. random | Match score vs. perfect minimax |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial policy | 0.6072 ± 0.0416 | 0.8004 | — | 0.5750 | 0.0056 |
| Initial PUCT 16 | 0.9080 ± 0.0055 | 0.8004 | 0.2529 | 0.7667 | 0.1972 |
| Initial PUCT 64 | 0.9766 ± 0.0020 | 0.8004 | 0.1510 | 0.9333 | 0.3306 |
| Trained policy | 0.9215 ± 0.0034 | 0.5676 | — | 0.9778 | 0.4806 |
| Trained PUCT 16 | 0.9718 ± 0.0029 | 0.5676 | 0.1235 | 0.9694 | 0.4889 |
| Trained PUCT 64 | 0.9917 ± 0.0018 | 0.5676 | 0.0629 | 0.9750 | 0.4889 |

The board census has no position-sampling error. A different tie/rollout seed can change a chosen move. SD is the sample standard deviation over three training seeds. A match score is wins plus half draws divided by games. The JSON gives W/D/L by seat and a conservative 95% Hoeffding interval for each matchup. Shared evaluation seeds allow comparisons on the same randomness schedule and induce dependence across rows. Three seeds give a limited estimate of future training variability. [Machine-readable summary](evidence/summary.json)

| Seed | Initial → final policy, optimal boards | Final PUCT 64, optimal boards | Initial → final PUCT 64 vs. minimax, W/D/L | Final policy CE / value MSE |
| --- | ---: | ---: | --- | ---: |
| 7 | 2,930 → 4,162 | 4,481 | 0/47/13 → 0/57/3 | 1.346 / 0.437 |
| 19 | 2,749 → 4,152 | 4,475 | 0/35/25 → 0/60/0 | 1.162 / 0.326 |
| 41 | 2,554 → 4,182 | 4,491 | 0/37/23 → 0/59/1 | 1.150 / 0.366 |

With a fixed 64 simulations, training improved the position decisions and minimax match score of every seed. Increasing trained search from 16 to 64 improved the position metric while the mean minimax match score stayed at 0.4889. The simulation comparison holds counts fixed across networks. It allows different elapsed times. At iteration 12 the complete 4,520-board sweep took 0.43–0.56 s for policy, 0.92–1.10 s at 16 simulations and 1.64–2.47 s at 64, including diagnostic bookkeeping and a fresh predictor per sweep.

| Final training variant | Network optimal, seeds 7 / 19 / 41 | Mean network MAE | Mean PUCT 64 optimal | Mean PUCT 64 match score vs. minimax |
| --- | --- | ---: | ---: | ---: |
| Standard | 92.08% / 91.86% / 92.52% | 0.568 | 99.17% | 0.489 |
| Zero root noise | 89.87% / 91.50% / 93.47% | 0.553 | 99.02% | 0.433 |
| No symmetry augmentation | 84.29% / 85.60% / 82.74% | 0.620 | 97.90% | 0.414 |

Removing augmentation hurt the policy for all three seeds. Removing root noise had a mixed effect. Seed 41 improved its policy accuracy and the mean raw value MAE fell, while the mean minimax match score with search fell. Each ablation changes one configuration field. Once training diverges, the generated games and replay draws also diverge.

**Generalization beyond replay.** For each seed, the final replay contains all of its training positions because capacity exceeds the number generated. Partition the entire census by whether any rotation or reflection occurs in that replay. Compare initialization and final predictions on the *same* absent boards. Seed 7 improved from 69.6% to 92.2% on 1,956 boards, seed 19 from 61.8% to 90.6% on 2,490 and seed 41 from 57.7% to 92.1% on 2,404. These are endogenous coverage sets, defined by each run's trajectories. Source labels never enter training. More updates do not guarantee a better value head at every checkpoint. For seed 19, training value loss fell from 0.5225 to 0.4097 between iterations 4 and 8 while full-census value MAE rose from 0.609 to 0.672.

![Per-seed Tic-Tac-Toe learning curves](evidence/tictactoe_learning.png)

## 6×6 Othello

The same MLP/trainer uses a 37-action output including pass. Each seed trained for 12 × 16 games, 48 simulations per move and 960 updates. Black and white alternate in evaluation. The fixed heuristic opponent uses corners, mobility and disc difference, with alpha-beta to a stated placement depth. PUCT gets 24 simulations in the study. The two move budgets have different computational costs.

| Seed | Positions | PUCT vs. random, initial → final score | PUCT vs. depth 2, initial → final score | Final vs. depth 2 as black, W/D/L | As white, W/D/L |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 | 6,227 | 0.617 → 0.900 | 0.050 → 0.350 | 17/0/13 | 4/0/26 |
| 19 | 6,234 | 0.767 → 0.900 | 0.117 → 0 | 0/0/30 | 0/0/30 |
| 41 | 6,226 | 0.775 → 0.875 | 0.108 → 0 | 0/0/30 | 0/0/30 |

These are 60 actual games per cell from the standard opening. Search against random improved from 0.719 ± 0.089 to 0.892 ± 0.014 across seeds. The corresponding policy-only scores were 0.603 ± 0.047 and 0.639 ± 0.111. Seed 41's policy-only score fell from 0.550 to 0.517. Against standard-opening depth-2 minimax the final PUCT mean was 0.117 with seed SD 0.202. Seed 19 scored 0.433 at iteration 4 and zero at iteration 12. In a separate seed-7 check with 64 simulations against depth 3 the agent went 9/0/31, including 0/0/20 as white. [Depth-3 match](benchmarks/othello6_depth3.json)

**Opening sensitivity.** The fixed opening and greedy agents can repeatedly visit the same lines. A supplemental evaluation drew 50 four-ply legal openings with seed 71000 and played each in both colors. It used every standard seed's initial and final checkpoint, 100 games each, the same depth-2 opponent and 24 simulations. There were 47 distinct move prefixes among the 50 draws.

| Seed | Initial W/D/L | Final W/D/L | Score change | Paired bootstrap 95% interval for change |
| --- | --- | --- | ---: | --- |
| 7 | 8/0/92 | 25/0/75 | +0.170 | [0.070, 0.270] |
| 19 | 11/0/89 | 15/4/81 | +0.060 | [−0.040, 0.165] |
| 41 | 5/0/95 | 14/3/83 | +0.105 | [0.035, 0.180] |

The bootstrap resampled 50 opening pairs with replacement 10,000 times using seed 17001. Both colors and both checkpoints for one opening stay together. The intervals describe opening/game variation conditional on each trained network. The stored per-checkpoint Hoeffding bounds likewise use 50 independent opening pairs. The final models still lost 75–83 of the 100 games per seed. The score improvements support limited learning under this protocol. [Raw openings, outcomes and uncertainty](evidence/othello6/openings/)

The evaluations exercised real passes. For example, 34 of seed 7's 60 final standard-opening games against depth 2 contained a pass. On both board sizes regression tests cover a forced pass, a finished tie, early termination, immutability, edge wrapping, and captures in eight directions. An unchanged board after a pass has a different side-to-move cache key. The notebook's two-game Othello exercise and the 8×8 training-path test serve as execution checks.

![Per-seed Othello learning curves](evidence/othello6_learning.png)

## Throughput, checkpoints and compute

We profiled complete self-play games before choosing the optimization. For 6×6 Othello, the reference made 188,723 directional flip calls over four games. Repeated requests for placements from terminal checks, legal masking and expansion accounted for much of that work. A bounded 4,096-entry placement cache belongs to each Othello instance. It stores only immutable legal placements keyed by board and side. Setting its size to zero runs the original directional calculation. The optimized search also computes the parent exploration factor once per selection, and samples only when multiple children tie. Inference enters PyTorch inference mode on cache misses and puts the fixed model into evaluation mode once.

| Four games at 32 simulations, seed 23 | Median reference time | Median updated time | Positions/s, reference → updated | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Tic-Tac-Toe, 31 positions | 0.0592 s | 0.0403 s | 524 → 770 | 1.47× |
| Othello 6×6, 132 positions | 0.5545 s | 0.3029 s | 238 → 436 | 1.83× |

Each entry is the median of three fresh repetitions after a separate instrumented run. The before/after comparisons used the same model initialization, root noise, simulation count and action RNG. All recorded boards, player signs, policy targets and value labels had identical SHA-256 digests in each pair. The updated Othello workload made 61,002 flip calls. The updated starter also reproduced all seven 100-game match records, by seat. The reference and updated TTT training histories were identical on this machine. Timings describe these local workloads. [Reference profile](benchmarks/profile_before.json) · [Updated profile](benchmarks/profile_after.json) · [Updated arena](benchmarks/starter_rerun.json)

A fresh tree at each move keeps visit statistics and root noise local. Neural prediction caches contain clean priors/value only and live for one fixed set of weights. Rule caches remain valid across optimizer steps. The exact minimax baseline now shares deterministic rule scores across fresh tie-breaking agents on the same game instance. The measurement improved without adding a runtime dependency or parallel search implementation.

As a second-game equivalence check, we retrained the full 12-iteration 6×6 seed-7 schedule on the archived implementation. The 6,227 positions, all iteration records and all final weight tensors matched the updated implementation on the same stack. With the fixed final weights, the old search also reproduced the updated engine's 53/2/5 against random at 24 simulations and 9/0/31 against depth 3 at 64, including the seat splits. [Othello reference comparison](benchmarks/othello6_reference.json)

The **12 measured training runs** comprise three standard and six ablated Tic-Tac-Toe runs plus three standard Othello runs. In total they generated **4,032 games, 44,389 positions and 11,520 optimizer updates**. Summing per-run wall times for self-play and optimization gives 46.5 s for Tic-Tac-Toe and 69.3 s for Othello. Standard Tic-Tac-Toe runs took 5.4–6.3 s each and standard Othello runs 22.2–24.1 s. Serialization, evaluation and startup are outside those timers. Some independent processes ran concurrently, so their timers include overlapping time.

The principal evaluation contains 42 Tic-Tac-Toe decision configurations, **189,840 graded position decisions**, and 24 Othello configurations. It played **7,920 standard-opening matches**, with 60 games against each of two opponents per configuration. The saved evaluation row timers sum to 155.6 s. Another **600** paired-opening games, the 40-game depth-3 check, five exhaustive baseline/starter diagnostics, starter reproduction and notebook evaluations are separate from that total. The raw JSON contains the actual timings for each study row and matchup.

The project ships all 36 scheduled compact inference files, the historical starter and two complete resumable states. For a new study, the driver saves a latest full state for every run. The ZIP includes the original starter training state and the new first-seed Othello state to keep distribution size small. The Othello continuation command reached iteration 13 with 6,747 examples. The split-run regression compares the future model tensors, Adam state, replay, history and NumPy RNG bit for bit on this stack. [Checkpoint manifest](checkpoints/manifest.json)

## Executed commands and validation

Commands below use `python` for the activated validation interpreter. On this host the main environment was `/private/tmp/miniaz-env`. It was created with Python 3.12.16. The baseline starter training and arena also used an existing temporary interpreter with the same Python, NumPy and Torch versions. Project installation with `.[learn,dev]` and dependency consistency checks passed. Available local wheels supplied the core stack. Playwright was installed only for browser validation.

**Baseline in a separate checkout.** In the following shell transcript `project` is the updated source directory and `base` is the archived original. The optional `--output` flags keep the previous evidence intact.

```bash
project="$PWD"
base=/private/tmp/miniaz-baseline
mkdir -p "$base"
git archive cf9a8e1 | tar -xf - -C "$base"
cd "$base"
python -m pytest -q
python tools/validate_notebook.py
python train.py --config configs/tictactoe.json --iterations 12 --output "$base/retrained"
python train.py --resume checkpoints/tictactoe_training.pt --iterations 6 --output "$base/continued"
python tools/benchmark.py --output "$base/arena-rerun.json"
python evaluate.py --checkpoint checkpoints/tictactoe.pt --opponent minimax --games 100 --simulations 64 --output "$base/cli-minimax.json"
python evaluate.py --checkpoint checkpoints/tictactoe.pt --agent policy --opponent random --games 100 --output "$base/cli-random.json"
cd "$project"
```

After the new study produced its checkpoints, we also ran these commands from the archived source for the Othello comparison.

```bash
cd "$base"
python train.py --config configs/othello6.json --iterations 12 --output "$base/othello6-retrained"
python evaluate.py --checkpoint "$project/evidence/othello6/standard/seed-7/model-012.pt" --opponent random --games 60 --simulations 24 --seed 60000 --output "$base/othello-random.json"
python evaluate.py --checkpoint "$project/evidence/othello6/standard/seed-7/model-012.pt" --opponent minimax --games 40 --simulations 64 --seed 10000 --output "$base/othello-d3.json"
cd "$project"
```

**Measured schedules.** Both study training phases ran once. We reran evaluation after adding the fixed final-replay partition and Othello pass counts. Reported rows come from the final evaluation pass. Repeated measurements of the same weights do not add training seeds. Ablation initialization weights equal those of their paired standard seeds.

```bash
python tools/study.py --config configs/study_tictactoe.json --output evidence --state-dir runs/study-state --phase train
python tools/study.py --config configs/study_othello6.json --output evidence --state-dir runs/study-state --phase train
python tools/study.py --config configs/study_tictactoe.json --output evidence --phase evaluate
python tools/study.py --config configs/study_othello6.json --output evidence --phase evaluate
python tools/diagnose.py --agent minimax --output evidence/baselines/minimax.json
python tools/diagnose.py --agent random --output evidence/baselines/random.json
python tools/diagnose.py --agent uct --simulations 64 --output evidence/baselines/uct64.json
python tools/diagnose.py --agent policy --output evidence/baselines/starter-policy.json
python tools/diagnose.py --agent neural --checkpoint checkpoints/tictactoe.pt --output evidence/baselines/starter64.json
python evaluate.py --checkpoint evidence/othello6/standard/seed-7/model-012.pt --opponent minimax --games 40 --output benchmarks/othello6_depth3.json
for seed in 7 19 41; do
  for iteration in 000 012; do
    python evaluate.py --checkpoint "evidence/othello6/standard/seed-$seed/model-$iteration.pt" \
      --opponent minimax --opponent-depth 2 --simulations 24 --games 100 --seed 60000 \
      --opening-plies 4 --opening-seed 71000 --output "evidence/othello6/openings/seed-$seed-$iteration.json"
  done
done
python tools/plot_study.py --input evidence
python tools/verify_evidence.py
```

**Reference and quick checks.** The two profile commands were run again back-to-back after the changes. The fast profiles used two self-play games per game type. The updated starter CLI checks matched the baseline W/D/L records. The fresh starter history and the six continuation iterations matched their archived-code reruns on the current stack.

```bash
python tools/profile_search.py --source "$base" --output benchmarks/profile_before.json
python tools/profile_search.py --output benchmarks/profile_after.json
python tools/benchmark.py --output benchmarks/starter_rerun.json
python tools/study.py --config configs/study_tictactoe.json --quick --output runs/quick
python tools/study.py --config configs/study_othello6.json --quick --output runs/quick
python train.py --config configs/tictactoe.json --iterations 12 --output runs/starter-reproduction
python train.py --resume checkpoints/tictactoe_training.pt --iterations 6 --output runs/continued
python train.py --resume checkpoints/othello6_training.pt --iterations 1 --output runs/othello6-continued
python evaluate.py --checkpoint checkpoints/tictactoe.pt --opponent minimax --games 100 --simulations 64 --output runs/starter-minimax.json
python evaluate.py --checkpoint checkpoints/tictactoe.pt --agent policy --opponent random --games 100 --output runs/starter-policy.json
```

**Tests, lesson and app.** The updated suite passed 73 tests. The generator source check covers every saved lesson definition and exercise. Two clean IPython workers each executed 44 code cells, produced six SVGs, passed widget move/inspect/reset checks and validated notebook schema. The standalone worker blocked the whole package namespace. A separate actual Jupyter kernel ran all 44 cells in sequence in a temporary directory with zero cell errors. The notebook trained 144 Tic-Tac-Toe games and ran exactly two Othello self-play games each time. Its final network chose optimally on 3,469 boards compared with 2,930 at initialization. Its inspected drawable position was lost by policy action 7 and preserved by search action 2. Notebook W/D/L records still matched the original shorter experiment. [Tests](benchmarks/python_validation.json) · [Notebook workers](benchmarks/notebook_validation.json) · [Jupyter execution](benchmarks/kernel_validation.json)

```bash
python -m pip install -e ".[learn,dev]"
python -m pip check
python -m pytest -q --junitxml=/private/tmp/miniaz-tests.xml
python tools/build_notebook.py
python tools/validate_notebook.py --write-outputs
python tools/build_notebook.py --check
mkdir -p /private/tmp/miniaz-kernel
cp Build_Mini_AlphaZero_Step_by_Step.ipynb /private/tmp/miniaz-kernel/lesson.ipynb
(cd /private/tmp/miniaz-kernel && jupyter-nbconvert --to notebook --execute lesson.ipynb --output executed.ipynb --ExecutePreprocessor.timeout=180 --ExecutePreprocessor.kernel_name=python3)
python tools/validate_browser.py --browser-config /private/tmp/miniaz-chrome.json
python play.py --cli </dev/null
python play.py --cli --game othello6 --human -1 --simulations 24 </dev/null
```

Notebook validation set `MPLBACKEND=Agg` and used temporary Matplotlib/IPython directories. The browser config selected the installed Google Chrome executable. The headless check exercised both neural models, the 8×8 fallback, seats, actual moves, undo, hints, mobile layout and results. It recorded zero JavaScript errors and zero external requests. A separate `python play.py --port 0` process exposed both bundled models on loopback and played a 24-visit Othello move through its HTTP API. [Browser checks](benchmarks/browser_validation.json)

**Installation and release.** A wheel was built with `python -m pip wheel --no-deps --no-build-isolation --wheel-dir /private/tmp/miniaz-wheel .` and installed with its core dependencies into a fresh Python 3.12 environment. From outside the checkout, isolated Python imported the package from site-packages, read the packaged browser HTML, solved all 4,520 positions and ran eight-simulation searches using both distributed games' weights. [Wheel validation](benchmarks/package_validation.json)

The source ZIP contains 146 files. Its allowlist includes source, tests, the executed notebook, configurations, trained artifacts and evidence. We checked archive paths, CRCs and byte equality with the source tree, then extracted it into a fresh directory. The extracted project passed all 73 tests, verified all 36 study snapshots, rebuilt the wheel, executed both notebook validator modes, and reproduced the starter's 4,481 optimal search decisions. The archive excludes Git metadata, local environments, caches, scratch runs and credentials.

```bash
python tools/package_project.py
python -m zipfile -t mini-alphazero.zip
python -m zipfile -e mini-alphazero.zip /private/tmp/miniaz-delivery
cd /private/tmp/miniaz-delivery/mini-alphazero
python -m pytest -q
python tools/verify_evidence.py
python tools/build_notebook.py --check
python tools/validate_notebook.py
python tools/diagnose.py --agent neural --simulations 64 --output /private/tmp/miniaz-delivery-exact.json
```

## Remaining limitations and next experiments

- The exact census covers Tic-Tac-Toe exhaustively. Its equal weighting gives late positions much more representation than an opening-based match distribution. Repeating tie/rollout seeds would quantify decision variability on the same census.
- Three independent training seeds expose real variation but leave substantial uncertainty about other initializations. A larger study can fix a new set of training and evaluation seeds before looking at results. Search-budget sweeps here hold simulation counts fixed. A separate equal-time experiment would answer a different deployment question.
- The 6×6 models remain weak against the fixed heuristic. A higher-budget study should retain both seats and paired openings, add an opponent set beyond minimax and random, and evaluate predeclared checkpoints. The 48-iteration command in the README is a longer profile for future work. The shipped 8×8 evidence covers rules and execution only.
- Self-play value targets estimate the continuation the current players produce. The remaining raw value errors and the quiet-position failures suggest measuring value calibration by exact outcome and deeper tactical horizon before increasing model size. Batched inference across independent games is a possible extension if a larger workload becomes inference-bound.

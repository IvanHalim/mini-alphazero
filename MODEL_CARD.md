# Supplied self-play models

## Original Tic-Tac-Toe starter

`checkpoints/tictactoe.pt` is the original inference artifact. `checkpoints/tictactoe_training.pt` is its resumable state. All three files in the original manifest, including the loss history, retain their original SHA-256 digests. [Manifest](checkpoints/manifest.json)

| Property | Setting |
| --- | --- |
| Input and heads | Two relative occupancy planes, two 64-unit ReLU layers, nine policy logits, tanh value, 6,026 parameters |
| Training | Seed 7, 12 iterations, 384 self-play games, 2,763 positions, 960 updates, batch 64 |
| Search | 64 simulations, PUCT constant 1.5, root noise fraction 0.25, Dirichlet alpha 0.3 |
| Action choice | Sample for six plies, then choose a most-visited action |
| Targets | Normalized visits and final result for the player to move |
| Optimizer | Adam, learning rate 0.003, weight decay 0.0001, gradient norm limit 5 |
| Symmetry | A uniformly sampled rotation/reflection per replay draw |

The final checkpoint was selected by iteration count. In the original 100-game benchmark, 64-simulation PUCT drew 94 and lost 6 against perfect minimax. With evaluation seed 90000 it chose an optimal action on 4,481 of 4,520 reachable unfinished boards. The network alone chose optimally on 4,162. Raw value MAE against optimal play was 0.552. [Original arena](benchmarks/arena.json) · [Exact search diagnostics](evidence/baselines/starter64.json) · [Network-only diagnostics](evidence/baselines/starter-policy.json)

## Study checkpoints

The study includes every scheduled inference checkpoint under `evidence/<game>/<variant>/seed-<seed>/model-<iteration>.pt`. Iteration 000 records initialization. Each checkpoint carries its game, architecture width, configuration and iteration. The seeds are 7, 19 and 41. Standard runs save iterations 0, 4, 8 and 12. Tic-Tac-Toe ablations save initialization and iteration 12. The evaluation uses the end of the schedule for every seed. [Configurations](configs/) · [Training and evaluation records](evidence/)

The playable 6×6 Othello model is `evidence/othello6/standard/seed-7/model-012.pt`, the first configured seed. `checkpoints/othello6_training.pt` contains its model, optimizer, replay, history and RNG state. Its input is two 6×6 planes, its two hidden layers have 128 units, and its 37 policy logits include pass. It trained on 192 games and 6,227 positions under 48-simulation self-play, with 960 Adam updates. [Othello settings](configs/othello6.json)

At 24 evaluation simulations the three Othello models scored 0.900, 0.900 and 0.875 against random from the standard opening. Against depth-2 minimax their standard-opening scores were 0.350, 0 and 0. With the same 50 four-ply openings in both colors, the trained scores were 0.250, 0.170 and 0.155. Each setting defines a different distribution of games. The Othello value head predicts the eventual signed result under self-play. [Paired-opening evidence](evidence/othello6/openings/paired_summary.json)

All weights were initialized locally and trained only on self-play. The exact solver and the heuristic opponent supply evaluation labels and opponents. The notebook trains a separate 144-game Tic-Tac-Toe model and runs two games of 6×6 Othello as an exercise. Standard 8×8 Othello is covered by rules and pipeline tests. Playing-strength measurements here concern 3×3 Tic-Tac-Toe and 6×6 Othello.

Load trusted artifacts with the project's state-dictionary loaders. Inference is CPU-sized and intended for lessons, experiments and local play. The MIT license covers code and supplied model artifacts. [Learning curves, limitations and validation](IMPROVEMENT_REPORT.md)

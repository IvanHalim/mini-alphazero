# Tic-Tac-Toe starter model

- File: `checkpoints/tictactoe.pt`.
- Purpose: learning, local play, and reproducible algorithm comparisons.
- Architecture: two occupancy planes, two 64-unit ReLU layers, nine policy logits and a tanh value; 6,026 trainable parameters.
- Training data: 384 generated self-play games, 2,763 recorded positions. No human games or minimax labels.
- Training: 12 iterations, 64 simulations per move, 80 minibatch updates per iteration, batch size 64, seed 7. Full settings: `configs/tictactoe.json`.
- Targets: normalized root visits and final outcome from the player-to-move's perspective. Eight board symmetries sampled during training.
- Exploration: Dirichlet alpha 0.3, noise fraction 0.25; sample actions for the first six plies, then choose a most-visited action. Policy targets remain normalized visits at all plies.
- Optimizer: Adam, learning rate 0.003, L2 weight decay 0.0001, gradient norm clipping at 5.0.
- Training checkpoint: `checkpoints/tictactoe_training.pt` includes replay, optimizer and RNG state. `checkpoints/tictactoe_history.json` records the iteration outcomes and losses.
- Evaluation: 100 games per matchup, alternating seats; seed 20000, 64 simulations for search agents, no root noise. Raw results: `benchmarks/arena.json`.
- Result: trained PUCT drew 94 and lost 6 against perfect minimax; untrained PUCT drew 76 and lost 24 at the same simulation budget. One training seed is insufficient to establish robustness.
- Limits: not optimal, value is not a calibrated win probability, metrics depend on opponent and search budget. Othello support does not imply this model transfers to Othello. No Othello strength checkpoint is supplied.
- Selection: fixed final iteration checkpoint; no evaluation-based checkpoint selection or repeated training-seed selection.
- License: MIT, as included in this project.

The standalone notebook trains its own smaller experiment (144 Tic-Tac-Toe games). Its saved results are distinct from this starter checkpoint. The notebook's two-game Othello model is only a pipeline smoke test.

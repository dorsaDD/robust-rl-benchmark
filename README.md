# Robust Reinforcement Learning under Environmental Uncertainty

A small, reproducible research project investigating how reinforcement-learning policies behave when their environments become stochastic.

The original 5×5 task measures learning over time. A [7×7 maze experiment](#maze-experiment) compares Q-learning, DQN, PPO and a random policy under a tighter deadline.

![Success across nine slip levels for the original policies and DQN diagnostics](docs/maze.svg)

The original DQN never reached the goal during training. Giving it distance feedback during training helped three of five seeds solve the clean maze. [See the diagnostic runs](#dqn-diagnostics) for the differences between training conditions.

## Question
How much does a Q-learning agent trained with deterministic transitions degrade when evaluated with probabilistic action slips?

## Implemented
- Discrete GridWorld with walls, configurable rewards, episode time limits and stochastic actions.
- Tabular epsilon-greedy Q-learning.
- Separation of training from greedy evaluation.
- Multiple seeds and CSV checkpoints across test-time slip conditions.
- Unit tests and GitHub Actions for reproducibility.

## Run locally
Requires Python 3.11+.

```bash
git clone https://github.com/dorsaDD/robust-rl-benchmark.git
cd robust-rl-benchmark
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
python experiments/run_q_learning.py
```

The experiment produces `results/raw/q_learning.csv`, with one row per evaluation checkpoint, seed and slip condition. The maze experiment writes to a separate directory.

## Analyze real experimental data

After running the experiment, create seed-level summaries and plots:

```bash
python experiments/analyze_results.py
```

This produces `results/figures/summary.csv`, `learning_curves.png`, and `robustness_by_slip.png`. Error bars represent **standard deviation across seeds**, not confidence intervals. Figures are generated from the actual experiment CSV; they are not example outcomes.

## Original 5×5 evaluation
The training environment has slip probability 0. Evaluation uses the same map with slip probabilities 0, 0.1, 0.2 and 0.3. We report success rate, average episode return and episode length for each condition. This is a **transition-robustness test**, not evidence of generalization to unseen maps.

At the final checkpoint all five seeds achieved 100% success across all four settings. Mean episode length still rose from 8.00 steps without slip to 11.85 at 30% slip. The 100-step deadline leaves ample room for recovery.

## Maze experiment

After installing the development dependencies, run either the lightweight comparison or all four policies.

```bash
python -m rrl.stress
# Optional neural agents
python -m pip install "stable-baselines3==2.9.2"
python -m rrl.stress --deep
```

Each run writes raw.csv, summary.csv and comparison.png under `results/stress/baseline` or `results/stress/all`. The [reference measurements](docs/maze_runs.csv) contain one row per policy, seed and slip level.

Two staggered walls force a detour. The shortest route takes 20 moves and the episode ends after 36. A slip rotates the chosen direction left or right with equal probability. A blocked move still costs a step. Reaching the goal on move 36 counts as success.

Each learned policy trains for 20,000 interactions without slips on this maze. We freeze it and evaluate 100 episodes per seed at each of nine slip probabilities. Tabular ties are broken randomly. Neural agents use deterministic predictions. A uniform random policy provides a control. Evaluation starts with the same environment seed for each policy within a condition, though different episode lengths can desynchronize noise draws.

The plot shows sample SD across five seed means. The CSV also reports approximate two-sided 95% Student t interval half-widths (4 degrees of freedom). With only five seeds, intervals can be unstable and zero observed variance does not imply certainty. Episode length includes timeouts. Equal training interactions do not equalize compute or tuning effort. Both layout and deadline changed from the original experiment, so their individual effects cannot be separated.

Reference run on CPU with Python 3.12, NumPy 2.3.5, Gymnasium 1.4.0, PyTorch 2.9.1 and Stable-Baselines3 2.9.2.

### Mean success across five seeds

| Slip | Random | Q-learning | DQN | PPO |
|---:|---:|---:|---:|---:|
| 0% | 0.0% | 100.0% | 0.0% | 100.0% |
| 10% | 0.0% | 99.8% | 0.0% | 97.8% |
| 20% | 0.0% | 95.6% | 0.0% | 95.8% |
| 30% | 0.0% | 74.6% | 0.2% | 74.6% |
| 40% | 0.0% | 39.6% | 0.0% | 44.0% |
| 50% | 0.0% | 13.0% | 0.0% | 14.8% |
| 60% | 0.0% | 1.4% | 0.0% | 1.4% |
| 70% | 0.0% | 0.0% | 0.0% | 0.0% |
| 80% | 0.0% | 0.0% | 0.0% | 0.0% |

Q-learning and PPO both reached 74.6% at 30% slip. DQN failed to reach the goal even without slips in this run. Its near-zero scores do not isolate sensitivity to noise. 
## DQN diagnostics

All five configurations used 20,000 interactions per seed. Each evaluation used the original start, rewards and deadline. The [training logs and evaluation results](docs/dqn_study.csv) repeat the same training counts across slip rows for each seed. The first goal is blank if training never reached it.

- **Original** reproduced all 45 original DQN measurements. No training episode reached the goal in any seed.
- **Revised** updated the target every 100 steps, used a learning rate of 0.001 and decayed exploration over 60% of training to 0.1. Training still recorded zero goals.
- **Mixed** used the revised settings and sampled a uniform nonterminal starting cell half the time. Each seed reached the goal 15–83 times during training. None solved the clean evaluation from the original start.
- **Linear Q head** removed the hidden layers and raised the learning rate to 0.01 with mixed starts. Clean success remained zero. Both changes were made together.
- **DQN + map hint** kept the original start and revised settings. A shortest-path search supplied a training bonus of 0.1 times the reduction in remaining distance. This uses privileged map information. Three of five policies solved the clean maze. Mean success reached 77% at 20% slip and 64.8% at 30% slip. Slips can move a stuck policy out of a loop.

These exploratory runs reuse the same five seeds. The map-assisted result does not establish an improvement under the original training conditions.

```bash
# Regenerate the chart from the checked-in measurements
python experiments/maze_chart.py
# With Stable-Baselines3 installed, retrain into results/stress/dqn_study.csv
python -m rrl.dqn_study
```

## Structure

| Location | Responsibility |
| --- | --- |
| `src/rrl/environments/gridworld.py` | Gymnasium environment |
| `src/rrl/agents/q_learning.py` | Tabular learning algorithm |
| `src/rrl/training/loop.py` | Training and evaluation |
| `src/rrl/seeding.py` | Reproducible random streams |
| `configs/q_learning.yaml` | Experiment settings |
| `experiments/run_q_learning.py` | Multi-seed experiment |
| `tests/` | Regression tests |
| `docs/research_plan.md` | Research goals, limitations and future work |

The Python source files are the maintained version of the project.

## Roadmap
- [x] Reproducible GridWorld and Q-learning baseline.
- [x] Unit tests and CI configuration.
- [x] Add an analysis script for CSV summaries and seed-level plots.
- [ ] Replicate the maze comparison on additional layouts.
- [x] Add robust evaluation and uncertainty estimates.
- [x] Evaluate Stable-Baselines3 DQN and PPO with matched interaction budgets.
- [ ] Study observation noise, reward specification and unseen layouts.

## Author
Dorsa Dastyafteh · Computer Science and Data Analysis, University of Messina.

This independent learning and research portfolio project is separate from ongoing thesis work on seismic time-series clustering. See the [research protocol](docs/research_plan.md) for experimental details.

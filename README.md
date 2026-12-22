# Robust Reinforcement Learning under Environmental Uncertainty

A small, reproducible research project investigating how reinforcement-learning policies behave when their environments become stochastic.

**Current status — Phase 1:** Gymnasium GridWorld and tabular Q-learning baseline. **DQN, PPO and broader robustness experiments are planned, not implemented.** No experimental findings are claimed yet.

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

The experiment produces `results/raw/q_learning.csv`, with one row per evaluation checkpoint, seed and slip condition. Run the command yourself to generate real measurements; no numbers or plots are pre-populated.

## Analyze real experimental data

After running the experiment, create seed-level summaries and plots:

```bash
python experiments/analyze_results.py
```

This produces `results/figures/summary.csv`, `learning_curves.png`, and `robustness_by_slip.png`. Error bars represent **standard deviation across seeds**, not confidence intervals. Figures are generated from the actual experiment CSV; they are not example outcomes.

## What is actually evaluated?
The training environment has slip probability 0. Evaluation uses the same map with slip probabilities 0, 0.1, 0.2 and 0.3. We report success rate, average episode return and episode length for each condition. This is a **transition-robustness test**, not evidence of generalization to unseen maps.

See [research protocol](docs/research_plan.md) for limitations and the planned extension to DQN/PPO.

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
- [ ] Run and independently verify experiments before reporting outcomes.
- [ ] Add robust evaluation and uncertainty estimates.
- [ ] Implement DQN and PPO with fair, matched experimental protocols.
- [ ] Study observation noise, reward specification and unseen layouts.

## Author
Dorsa Dastyafteh · Computer Science and Data Analysis, University of Messina.

This independent learning and research portfolio project is separate from ongoing thesis work on seismic time-series clustering. See the [research protocol](docs/research_plan.md) for experimental details.

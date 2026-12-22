# Research protocol (draft)

## Phase 1: baseline
Train Q-learning in a deterministic 5x5 GridWorld. At evaluation checkpoints, test the greedy policy in the **same layout**, with stochastic transitions at slip probabilities 0, 0.1, 0.2 and 0.3.

**Research question:** How much does transition noise degrade policy success and path efficiency?

### Variables
- Independent variable: test-time slip probability.
- Controlled conditions: grid layout, reward function, learning budget, training configuration.
- Outcomes: greedy-policy success rate, episode length and average return.
- Replications: five seeds for an engineering pilot; a later preregistered study should use more seeds.

### Methodological constraints
- Count environment interactions rather than epochs as the learning budget.
- Use separate training and evaluation environments and distinct RNGs.
- Do not learn during evaluation.
- Treat true termination and time-limit truncation differently when bootstrapping.
- Report mean, variability, and seed-level measurements; no significance claims from a single seed.
- Avoid comparing returns if future reward functions use different scales.
- This test does **not** evaluate held-out layout generalization.

## Planned work, not implemented
1. Generate reproducible plots and summary tables from real CSV outputs.
2. Replicate the baseline with additional independently seeded runs.
3. Add DQN and PPO baselines with equal interaction budgets and tuning reports.
4. Evaluate observation noise, reward shaping and genuinely held-out maps, ensuring fair observation encodings.
5. Produce a research report with uncertainty, counterexamples and limitations.

A manuscript is an aspiration, not a completed result.

"""Summarize real multi-seed Q-learning results and generate publication-ready plots."""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


def summarize(rows):
    groups = defaultdict(dict)
    required = {"seed", "step", "eval_slip", "success_rate"}
    for row in rows:
        if not required.issubset(row):
            raise ValueError(f"Missing columns: {sorted(required - set(row))}")
        step, slip, seed = int(row["step"]), float(row["eval_slip"]), int(row["seed"])
        success = float(row["success_rate"])
        if step < 1 or not 0 <= slip <= 1 or not 0 <= success <= 1:
            raise ValueError("Invalid step, slip probability, or success rate")
        if seed in groups[(step, slip)]:
            raise ValueError("Duplicate seed at a checkpoint and slip condition")
        groups[(step, slip)][seed] = success
    if not groups:
        raise ValueError("No experiment records supplied")
    result = []
    for (step, slip), values_by_seed in sorted(groups.items()):
        values = list(values_by_seed.values())
        result.append({
            "step": step,
            "eval_slip": slip,
            "n_seeds": len(values),
            "mean_success_rate": statistics.mean(values),
            "sd_success_rate": statistics.stdev(values) if len(values) > 1 else 0.0,
        })
    return result


def make_plots(summary, directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for slip in sorted({record["eval_slip"] for record in summary}):
        rows = [record for record in summary if record["eval_slip"] == slip]
        ax.plot(
            [record["step"] for record in rows],
            [record["mean_success_rate"] for record in rows],
            marker="o",
            label=f"Slip = {slip:g}",
        )
    ax.set(
        xlabel="Training environment interactions",
        ylabel="Mean evaluation success rate",
        title="Q-learning under stochastic transitions",
        ylim=(0, 1.05),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "learning_curves.png", dpi=180)
    plt.close(fig)

    final_step = max(record["step"] for record in summary)
    final = [record for record in summary if record["step"] == final_step]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        [record["eval_slip"] for record in final],
        [record["mean_success_rate"] for record in final],
        yerr=[record["sd_success_rate"] for record in final],
        marker="o",
        capsize=4,
    )
    ax.set(
        xlabel="Evaluation slip probability",
        ylabel="Mean success rate (error bars = SD across seeds)",
        title=f"Transition robustness after {final_step:,} training steps",
        ylim=(0, 1.05),
    )
    fig.tight_layout()
    fig.savefig(directory / "robustness_by_slip.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/raw/q_learning.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    with args.input.open(newline="", encoding="utf-8") as file:
        summary = summarize(list(csv.DictReader(file)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    make_plots(summary, args.output_dir)
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()

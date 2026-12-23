"""Render the README figure from seed-level measurements without retraining."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from rrl.stress import SEEDS, SLIPS

LABELS = {
    "q": "Q-learning",
    "ppo": "PPO",
    "original": "DQN original",
    "revised": "DQN revised",
    "mixed": "DQN mixed",
    "linear": "Linear Q head",
    "hint": "DQN + map hint",
    "random": "Random",
}


def rates(baseline, study):
    samples = defaultdict(dict)
    for row in [*baseline, *study]:
        name = row.get("variant", row.get("agent"))
        if name == "dqn":
            continue
        key = (name, float(row["slip"]))
        seed = int(row["seed"])
        value = float(row["success_rate"])
        if seed in samples[key] or not 0 <= value <= 1:
            raise ValueError("Duplicate seed or invalid rate")
        samples[key][seed] = value
    if set(samples) != {(n, s) for n in LABELS for s in SLIPS} or any(
        set(group) != set(SEEDS) for group in samples.values()
    ):
        raise ValueError("Incomplete experiment")
    return {k: 100 * mean(g.values()) for k, g in samples.items()}


def chart(data):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 488" width="960" height="488">',
        '<rect width="960" height="488" fill="#f7fafc"/>',
        '<g font-family="Arial,sans-serif" fill="#172f46">',
    ]

    def label(x, y, value, size=16, color="#172f46", anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{color}">{value}</text>'
        )

    label(22, 35, "Maze success by evaluation slip probability", 24)
    label(22, 61, "Mean success (%) across five seeds · 100 episodes per seed and condition", 15)
    label(22, 97, "Slip", 15)
    for j, s in enumerate(SLIPS):
        label(201 + 88 * j, 97, f"{s:.0%}", 15, anchor="middle")
    for i, (name, title) in enumerate(LABELS.items()):
        y = 108 + 42 * i
        label(22, y + 25, title)
        for j, s in enumerate(SLIPS):
            v = data[name, s]
            x = 159 + 88 * j
            color = "#" + "".join(
                f"{round(a + (b - a) * v / 100):02x}" for a, b in [(231, 9), (239, 85), (246, 112)]
            )
            parts.append(f'<rect x="{x}" y="{y}" width="84" height="38" rx="4" fill="{color}"/>')
            label(x + 42, y + 25, f"{v:.1f}", 16, "white" if v > 55 else "#102438", "middle")
    label(
        22, 469, "7 × 7 maze · 36 moves per episode · 20,000 training steps per learned policy", 14
    )
    return "\n".join([*parts, "</g></svg>"])


if __name__ == "__main__":
    with open("docs/maze_runs.csv") as a, open("docs/dqn_study.csv") as b:
        data = rates(csv.DictReader(a), csv.DictReader(b))
    Path("docs/maze.svg").write_text(chart(data), encoding="utf-8")

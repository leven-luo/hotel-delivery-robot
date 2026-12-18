"""Validation curves during SAC training (final report): collision rate and return vs steps, 3 seeds.

    python -m rl.plot_training        # reads runs/group{B,C}_900k_s{0,1,2}/validation.json
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GROUPS = [("B", "_900k", "#2c7fb8", "-", "B (learned speed)"), ("C", "_900k", "#8e44ad", "-", "C (speed + tray)")]


def load(g, tag):
    runs = []
    for s in range(3):
        v = json.loads(Path(f"runs/group{g}{tag}_s{s}/validation.json").read_text())
        v = v if isinstance(v, list) else next(iter(v.values()))
        runs.append(v)
    steps = np.array([r["timesteps"] for r in runs[0]])
    n = min(len(r) for r in runs)
    get = lambda k: np.array([[r[i][k] for i in range(n)] for r in runs])
    return steps[:n] / 1000, 100 * get("collision"), get("return")


fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.2))
for g, tag, c, ls, lab in GROUPS:
    x, col, ret = load(g, tag)
    for ax, y in ((axes[0], col), (axes[1], ret)):
        k = 3  # moving average over 3 evaluations (60k steps) to reduce noise from 100-episode estimates
        ys = np.array([np.convolve(r, np.ones(k) / k, mode="valid") for r in y])
        xs = x[k - 1:]
        ax.plot(xs, ys.mean(0), color=c, ls=ls, lw=1.6, label=lab)
        if tag:
            ax.fill_between(xs, ys.min(0), ys.max(0), color=c, alpha=0.15, lw=0)
axes[0].set_ylabel("validation collisions (%)")
axes[1].set_ylabel("validation return")
for ax in axes:
    ax.set_xlabel("training steps (thousands)")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig("results/training_curves.png", dpi=220)
print("Wrote results/training_curves.png")

"""Fig. 1 of the report: approach speed at blind vs open doorways, A (1.2 m/s) and B/C over 3 seeds.

    python -m rl.plot_approach_seeds              # runs/groupB_s0..s2, runs/groupC_s0..s2
    python -m rl.plot_approach_seeds _900k        # runs/groupB_900k_s0..s2, runs/groupC_900k_s0..s2

Uses the same 100 no-pedestrian approach cases as rl.evaluate_delivery; writes results/approach_3seeds.png.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys

import numpy as np

from control.reference import PresetSpeed
from rl.evaluate_delivery import BINS, approach_cases, load_model, run_episode
from sim.delivery_env import DeliveryConfig, DeliveryEnv

N = 100
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
cases = approach_cases(N)


def curves(env, policy):
    out = {True: [], False: []}
    for seed, layout, ped, params in cases:
        d, v = run_episode(env, policy, seed, layout, ped, params, trace=True)["trace"]
        idx = np.digitize(d, BINS) - 1
        out[layout.door_blind].append([v[idx == b].mean() if np.any(idx == b) else np.nan for b in range(len(BINS) - 1)])
    return {k: np.nanmean(np.array(c), axis=0) for k, c in out.items()}


panels = []
ff = DeliveryEnv(DeliveryConfig(tray_mode="feedforward"))
panels.append(("A: preset 1.2 m/s", [curves(ff, PresetSpeed(ff, 1.2))]))
for g in ("B", "C"):
    runs = []
    for s in range(3):
        _, env, pol = load_model(f"runs/group{g}{TAG}_s{s}")
        runs.append(curves(env, pol))
    title = "B: learned speed + feedforward tray" if g == "B" else "C: learned speed + residual tray"
    panels.append((title + " (3 seeds)", runs))

centers = 0.5 * (BINS[:-1] + BINS[1:])
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
for ax, (title, runs) in zip(axes, panels):
    for blind, color, ls, label in ((True, "#c0392b", "-", "blind doorway"), (False, "#2c7fb8", "--", "open doorway")):
        arr = np.array([r[blind] for r in runs])
        m = arr.mean(0)
        ax.plot(centers, m, color=color, linestyle=ls, label=label, linewidth=2)
        if len(runs) > 1:
            ax.fill_between(centers, arr.min(0), arr.max(0), color=color, alpha=0.15, linewidth=0)
    ax.axvline(0.0, color="0.6", linewidth=0.8)
    ax.text(0.0, 0.47, " doorway", color="0.4", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("distance to doorway (m)")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
axes[0].set_ylabel("mean speed (m/s)")
axes[0].set_ylim(0.45, 1.3)
axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle(f"Approach speed without a pedestrian: same {N} layouts, blind vs open doorway (band = range over seeds)",
             fontsize=9)
fig.tight_layout()
out = f"results/approach_3seeds{TAG}.png"
fig.savefig(out, dpi=200)
print("Wrote", out)

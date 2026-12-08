"""Evaluate controllers on held-out test scenarios of the delivery env (simulator v1).

    python -m rl.evaluate_delivery --model runs/groupB_s0 --model runs/groupC_s0

Every controller runs on the same test cases (layout, pedestrian, physics), drawn from seeds
TEST_SEED + i, which are never used for training (seed * 1000 + env index) or model selection
(VALIDATION_SEED + i). Outputs in --out:
    summary_<time>.csv     one row per controller: rates with 95% Wilson intervals, delivery time
    episodes_<time>.csv    one row per controller and test case
    approach_<time>.png    mean speed vs distance to the doorway on no-pedestrian runs, blind vs open
                           doorway on the same geometry (the "anticipation vs reaction" figure)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from control.reference import PresetSpeed
from sim.delivery import DeliveryParams, Layout, PedestrianScenario
from sim.delivery_env import DeliveryConfig, DeliveryEnv

TEST_SEED = 10_000
BINS = np.arange(-0.5, 5.01, 0.25)  # distance to doorway, m


def test_cases(n: int, p_pedestrian: float = 0.5):
    cases = []
    for i in range(n):
        rng = np.random.default_rng(TEST_SEED + i)
        layout = Layout.sample(rng, door_blind=bool(rng.random() < 0.5))
        ped = PedestrianScenario.sample(rng, p_present=p_pedestrian)
        cases.append((TEST_SEED + i, layout, ped, DeliveryParams.sample(rng)))
    return cases


def approach_cases(n: int):
    """No-pedestrian runs on the same geometry with a blind and with an open doorway."""
    cases = []
    for i in range(n):
        rng = np.random.default_rng(TEST_SEED + 50_000 + i)
        layout = Layout.sample(rng, door_blind=True)
        params = DeliveryParams.sample(rng)
        for blind in (True, False):
            lay = replace(layout, door_blind=blind)
            cases.append((TEST_SEED + 50_000 + i, lay, PedestrianScenario(present=False), params))
    return cases


def run_episode(env: DeliveryEnv, policy, seed, layout, ped, params, trace: bool = False) -> dict:
    obs, _ = env.reset(seed=seed, options={"layout": layout, "pedestrian": ped, "params": params})
    if hasattr(policy, "reset"):
        policy.reset()
    dists, speeds = [], []
    while True:
        obs, _, term, trunc, info = env.step(policy(obs))
        if trace:
            dists.append(info["dist_to_door"])
            speeds.append(info["v"])
        if term or trunc:
            break
    out = {k: info[k] for k in ("success", "tipped", "t_first_tip", "collided", "arrived", "timeout",
                                "delivery_time", "risk_exceeded", "slip_risk", "ebrake_count",
                                "ped_present", "door_blind")}
    if trace:
        out["trace"] = (np.array(dists), np.array(speeds))
    return out


def load_model(run_dir: str | Path):
    from stable_baselines3 import SAC

    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "config.json").read_text())
    path = run_dir / "best_model.zip"
    model = SAC.load(path if path.exists() else run_dir / "final_model.zip", device="cpu")
    env = DeliveryEnv(DeliveryConfig(**meta["env"]))

    def policy(obs):
        return model.predict(obs, deterministic=True)[0]

    return f"{meta['group']}_{run_dir.name}", env, policy


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rate(rows, key) -> str:
    k, n = sum(bool(r[key]) for r in rows), len(rows)
    lo, hi = wilson(k, n)
    return f"{k / n:.1%} [{lo:.1%}, {hi:.1%}]" if n else "-"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", default=[], help="run directory from rl.train_delivery (repeatable)")
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--n-approach", type=int, default=100)
    p.add_argument("--cruise", type=float, nargs="+", default=[0.6, 0.9, 1.2], help="group A cruise speeds")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    entries = []
    fixed_env = DeliveryEnv(DeliveryConfig(tray_mode="fixed"))
    ff_env = DeliveryEnv(DeliveryConfig(tray_mode="feedforward"))
    for v in args.cruise:
        pol = PresetSpeed(fixed_env, v)
        entries.append((f"A_fixed_tray_v{v:.1f}", fixed_env, pol))
    for v in args.cruise:
        entries.append((f"A_ff_tray_v{v:.1f}", ff_env, PresetSpeed(ff_env, v)))
    entries += [load_model(path) for path in args.model]

    cases = test_cases(args.n_test)
    rows = []
    for name, env, policy in entries:
        t0 = time.time()
        for seed, layout, ped, params in cases:
            rows.append({"controller": name, "seed": seed, **run_episode(env, policy, seed, layout, ped, params)})
        print(f"  ran {name} ({time.time() - t0:.0f}s)", flush=True)

    summary = []
    for name, *_ in entries:
        mine = [r for r in rows if r["controller"] == name]
        ok = [r["delivery_time"] for r in mine if r["success"]]
        ped_blind = [r for r in mine if r["ped_present"] and r["door_blind"]]
        ped_open = [r for r in mine if r["ped_present"] and not r["door_blind"]]
        summary.append({
            "controller": name,
            "n": len(mine),
            "success": rate(mine, "success"),
            "tip_over": rate(mine, "tipped"),
            "collision": rate(mine, "collided"),
            "timeout": rate(mine, "timeout"),
            "risk_threshold_exceeded": rate(mine, "risk_exceeded"),
            "delivery_time_s": f"{np.mean(ok):.2f} ± {np.std(ok):.2f}" if ok else "-",
            "collision_blind_ped": rate(ped_blind, "collided"),
            "collision_open_ped": rate(ped_open, "collided"),
        })

    # Approach speed at blind vs open doorways (no pedestrian).
    approach = {}
    for name, env, policy in entries:
        if name.startswith("A_fixed"):
            continue
        curves = {True: [], False: []}
        for seed, layout, ped, params in approach_cases(args.n_approach):
            res = run_episode(env, policy, seed, layout, ped, params, trace=True)
            d, v = res["trace"]
            idx = np.digitize(d, BINS) - 1
            curves[layout.door_blind].append([v[idx == b].mean() if np.any(idx == b) else np.nan
                                              for b in range(len(BINS) - 1)])
        approach[name] = {k: np.nanmean(np.array(c), axis=0) for k, c in curves.items()}
        near = (BINS[:-1] >= 0.0) & (BINS[:-1] < 1.5)
        for s in summary:
            if s["controller"] == name:
                s["approach_v_blind_0_1.5m"] = f"{np.nanmean(approach[name][True][near]):.2f}"
                s["approach_v_open_0_1.5m"] = f"{np.nanmean(approach[name][False][near]):.2f}"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    keys = list(dict.fromkeys(k for s in summary for k in s))
    with (out / f"summary_{stamp}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)
    with (out / f"episodes_{stamp}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for s in summary:
        print(" | ".join(f"{k}: {s.get(k, '-')}" for k in keys))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping the approach-speed figure")
        return
    centers = 0.5 * (BINS[:-1] + BINS[1:])
    fig, axes = plt.subplots(1, len(approach), figsize=(3.2 * len(approach), 3.0), sharey=True, squeeze=False)
    for ax, (name, curves) in zip(axes[0], approach.items()):
        ax.plot(centers, curves[True], label="blind doorway", color="#c0392b")
        ax.plot(centers, curves[False], label="open doorway", color="#2c7fb8", linestyle="--")
        ax.axvline(0.0, color="0.6", linewidth=0.8)
        ax.set_title(name, fontsize=8)
        ax.set_xlabel("distance to doorway (m)")
        ax.invert_xaxis()
    axes[0][0].set_ylabel("mean speed (m/s)")
    axes[0][0].legend(fontsize=7)
    fig.suptitle(f"Approach speed, no-pedestrian runs (n = {args.n_approach} layouts each)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"approach_{stamp}.png", dpi=150)
    print(f"\nWrote {out}/summary_{stamp}.csv, episodes_{stamp}.csv, approach_{stamp}.png")


if __name__ == "__main__":
    main()

"""Zero-shot robustness tests: conditions that no policy saw in training.

    python -m rl.robustness --model runs/groupB_s0 ... --out results/robustness.csv

All controllers run the same blind-doorway encounters (a pedestrian is always present; seeds 70000+,
separate from training, validation and test). Conditions change the pedestrian or the floor; the robot
is not told about either. --tray-ablation compares the feedforward with and without the short preview.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from control.reference import PresetSpeed
from rl.evaluate_delivery import load_model, run_episode, test_cases
from sim.delivery import DeliveryParams, Layout, PedestrianScenario
from sim.delivery_env import DeliveryConfig, DeliveryEnv

ROBUST_SEED = 70_000
CONDITIONS = ("nominal", "fast", "late", "fast+late", "mu0.3", "mu0.2", "wet_patch")


def encounters(n: int, condition: str):
    """Same layouts, robots and base pedestrians for every condition; only the named factor changes."""
    cases = []
    for i in range(n):
        seed = ROBUST_SEED + i
        rng = np.random.default_rng(seed)
        layout = Layout.sample(rng, door_blind=True)
        ped = PedestrianScenario.sample(rng, present=True)
        params = DeliveryParams.sample(rng)
        u = rng.random(4)
        if "fast" in condition:
            ped = replace(ped, speed=1.4 + 0.6 * u[0])  # training: 0.8-1.4 m/s
        if "late" in condition:
            ped = replace(ped, trigger_dist=0.8 + 0.7 * u[1])  # training: 1.5-4.0 m
        if condition.startswith("mu"):
            params = replace(params, floor_mu=float(condition[2:]))
        if condition == "wet_patch":  # 1-2 m slippery patch that ends 0-0.5 m before the doorway
            end = layout.door_s - 0.5 * u[2]
            params = replace(params, wet_patch=(end - 1.0 - u[3], end, 0.2))
        cases.append((seed, layout, ped, params))
    return cases


def build(spec: str):
    if spec.startswith("A"):
        mode, v = ("fixed" if "fixed" in spec else "feedforward"), float(spec.split(":")[1])
        env = DeliveryEnv(DeliveryConfig(tray_mode=mode))
        return spec, env, PresetSpeed(env, v)
    return load_model(spec)


def job(args):
    import torch

    torch.set_num_threads(1)
    spec, condition, n = args
    name, env, policy = build(spec)
    if condition.startswith("tray"):
        cases = [(s, l, p, replace(q, ff_preview=condition != "tray_no_preview")) for s, l, p, q in test_cases(n)]
    else:
        cases = encounters(n, condition)
    keep = ("success", "tipped", "collided", "timeout", "delivery_time")
    return [{"controller": name, "condition": condition, "seed": c[0],
             **{k: v for k, v in run_episode(env, policy, *c).items() if k in keep}} for c in cases]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", default=[])
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--tray-ablation", action="store_true")
    p.add_argument("--no-preset", action="store_true")
    p.add_argument("--out", default="results/robustness.csv")
    args = p.parse_args()
    if args.tray_ablation:
        jobs = [(f"A_ff:{v}", c, 500) for v in (0.6, 0.9, 1.2) for c in ("tray_preview", "tray_no_preview")]
    else:
        specs = ([] if args.no_preset else ["A_fixed:1.2", "A_ff:0.6", "A_ff:0.9", "A_ff:1.2"]) + args.model
        jobs = [(s, c, args.n) for s in specs for c in args.conditions]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for (spec, cond, n), res in zip(jobs, pool.map(job, jobs)):
            rows += res
            r = lambda k: 100 * np.mean([x[k] for x in res])
            t = [x["delivery_time"] for x in res if x["success"]]
            print(f"{res[0]['controller']:18s} {cond:16s} n={n} success {r('success'):5.1f}  tip {r('tipped'):5.1f}  "
                  f"collision {r('collided'):5.1f}  timeout {r('timeout'):4.1f}  time {np.mean(t) if t else float('nan'):5.1f}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

"""Collision analysis under two emergency-brake rules (Section V-C of the final report).

    python -m rl.brake_rule --out results/brake_rule.csv

Runs the 500 held-out test cases (rl.evaluate_delivery) with the default brake rule and with the
alternative rule that does not brake once the robot front is inside the doorway zone, and records for
each collision whether the robot was standing still at contact.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from rl.evaluate_delivery import test_cases
from rl.robustness import build

SPECS = ["A_ff:0.9", "A_ff:1.2"] + [f"runs/group{g}{t}_s{s}" for t in ("", "_900k") for g in "BC" for s in range(3)]


def job(args):
    import torch

    torch.set_num_threads(1)
    spec, in_zone = args
    name, env, policy = build(spec)
    coll = stopped = 0
    for seed, layout, ped, params in test_cases(500):
        obs, _ = env.reset(seed=seed, options={"layout": layout, "pedestrian": ped,
                                               "params": replace(params, brake_in_zone=in_zone)})
        while True:
            obs, _, term, trunc, info = env.step(policy(obs))
            if term or trunc:
                break
        if info["collided"]:
            coll += 1
            stopped += env.sim.v < 0.05
    return {"controller": name, "rule": "default" if in_zone else "no_brake_in_zone", "collisions": coll,
            "stopped_at_contact": stopped, "n": 500}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="results/brake_rule.csv")
    args = p.parse_args()
    jobs = [(s, r) for s in SPECS for r in (True, False)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(job, jobs))
    for r in rows:
        print(r, flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

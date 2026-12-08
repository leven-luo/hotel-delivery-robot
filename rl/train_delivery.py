"""Train SAC on the closed-loop delivery env (simulator v1), group B or C.

    python -m rl.train_delivery --group B --timesteps 300000      # learned speed + feedforward tray
    python -m rl.train_delivery --group C --timesteps 300000      # learned speed + residual tray
    python -m rl.train_delivery --group C --tray learned          # absolute tray angles (ablation)

The best model is selected on validation seeds (VALIDATION_SEED + i); rl.evaluate_delivery reports
results on separate held-out test seeds.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from sim.delivery_env import DeliveryConfig, DeliveryEnv

try:
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import SubprocVecEnv
except ImportError as exc:  # pragma: no cover
    raise SystemExit("stable-baselines3 is not installed: run `pip install -e .` first") from exc

VALIDATION_SEED = 20_000


def rollout_stats(policy, cfg: DeliveryConfig, seeds) -> dict:
    """Run a deterministic policy (obs -> action) on the given seeds and aggregate the outcomes."""
    env = DeliveryEnv(cfg)
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        ret = 0.0
        while True:
            obs, r, term, trunc, info = env.step(policy(obs))
            ret += r
            if term or trunc:
                break
        rows.append({**info, "return": ret})
    ok = [r for r in rows if r["success"]]
    return {
        "n": len(rows),
        "success": float(np.mean([r["success"] for r in rows])),
        "tip": float(np.mean([r["tipped"] for r in rows])),
        "collision": float(np.mean([r["collided"] for r in rows])),
        "timeout": float(np.mean([r["timeout"] for r in rows])),
        "time": float(np.mean([r["delivery_time"] for r in ok])) if ok else float("nan"),
        "return": float(np.mean([r["return"] for r in rows])),
    }


class ValidationCallback(BaseCallback):
    """Every eval_freq steps, evaluate on validation seeds and keep the best model (by mean return)."""

    def __init__(self, cfg: DeliveryConfig, run_dir: Path, eval_freq: int, n_episodes: int, verbose: int = 1):
        super().__init__(verbose)
        self.cfg, self.run_dir, self.eval_freq, self.n_episodes = cfg, run_dir, eval_freq, n_episodes
        self.best = -np.inf
        self.history: list[dict] = []
        self._next = eval_freq

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next:
            return True
        self._next += self.eval_freq

        def policy(obs):
            return self.model.predict(obs, deterministic=True)[0]

        stats = rollout_stats(policy, self.cfg, range(VALIDATION_SEED, VALIDATION_SEED + self.n_episodes))
        stats["timesteps"] = self.num_timesteps
        self.history.append(stats)
        for k in ("success", "tip", "collision", "timeout", "time", "return"):
            self.logger.record(f"val/{k}", stats[k])
        if stats["return"] > self.best:
            self.best = stats["return"]
            self.model.save(self.run_dir / "best_model.zip")
        if self.verbose:
            print(f"[val] {self.num_timesteps:>8d} steps  success {stats['success']:.0%}  tip {stats['tip']:.0%}  "
                  f"collision {stats['collision']:.0%}  timeout {stats['timeout']:.0%}  time {stats['time']:.1f}s  "
                  f"return {stats['return']:.1f}", flush=True)
        (self.run_dir / "validation.json").write_text(json.dumps(self.history, indent=2))
        return True


def make_env(cfg: DeliveryConfig, seed: int):
    def _init():
        env = Monitor(DeliveryEnv(cfg))
        env.reset(seed=seed)
        return env
    return _init


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", choices=["B", "C"], required=True)
    p.add_argument("--tray", choices=["residual", "learned"], default="residual", help="group C tray action")
    p.add_argument("--timesteps", type=int, default=300_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--eval-freq", type=int, default=20_000)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs")
    p.add_argument("--name", default=None)
    args = p.parse_args()

    cfg = DeliveryConfig(tray_mode="feedforward" if args.group == "B" else args.tray)
    name = args.name or f"group{args.group}{'' if args.group == 'B' else '_' + args.tray}_s{args.seed}_{time.strftime('%m%d_%H%M')}"
    run_dir = Path(args.out) / name
    run_dir.mkdir(parents=True, exist_ok=True)

    vec_env = SubprocVecEnv([make_env(cfg, args.seed * 1000 + i) for i in range(args.n_envs)])
    model = SAC("MlpPolicy", vec_env, seed=args.seed, verbose=0, learning_starts=5_000, batch_size=256,
                gamma=0.99, train_freq=1, gradient_steps=max(1, args.n_envs // 2),
                policy_kwargs={"net_arch": [256, 256]})
    callback = ValidationCallback(cfg, run_dir, args.eval_freq, args.eval_episodes)

    start = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=False)
    model.save(run_dir / "final_model.zip")
    meta = {
        "algo": "sac",
        "group": args.group,
        "env": asdict(cfg),
        "timesteps": args.timesteps,
        "seed": args.seed,
        "minutes": round((time.time() - start) / 60, 1),
        "best_validation_return": callback.best,
    }
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {run_dir} ({meta['minutes']} min)")


if __name__ == "__main__":
    main()

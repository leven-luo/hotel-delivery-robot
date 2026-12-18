"""Export synchronized episode traces for the interactive presentation demo (demo/index.html).

    python -m rl.export_demo            # writes demo/data.js and the standalone demo/delivery_demo.html

Each scenario holds one or more runs on a held-out test case. For every control step (25 Hz) a run
records the robot pose, the pedestrian, the observation the policy sees (grouped as in DeliveryEnv),
the action, the SAC critic's Q value, each reward term, tray and cup angles and episode events.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from control.reference import PresetSpeed
from rl.visualize_delivery import offset, pose, scenario
from sim.delivery import CLEAR_LONG, CORRIDOR_HALF_WIDTH, PED_START_Y
from sim.delivery_env import DeliveryConfig, DeliveryEnv

OUT = Path("demo/data.js")
B_RUN = "runs/groupB_s0"

SCENARIOS = [
    {
        "id": "tray",
        "title": "Tray: fixed vs feedforward",
        "note": "Same preset speed (1.2 m/s) and the same emergency stop; only the tray controller differs.",
        "seed": 10006, "blind": None, "ped": None,
        "runs": [("A_fixed:1.2", "A · fixed tray"), ("A_ff:1.2", "A · feedforward tray")],
    },
    {
        "id": "ped",
        "title": "Speed: preset vs learned, pedestrian at a blind doorway",
        "note": "Same test case (seed 10013). A drives a preset 1.2 m/s profile; B is the learned SAC speed policy.",
        "seed": 10013, "blind": None, "ped": None,
        "runs": [("A_ff:1.2", "A · preset 1.2 m/s"), ("B", "B · learned speed (SAC)")],
    },
    {
        "id": "blind",
        "title": "Why B slows: no pedestrian, blind vs open doorway",
        "note": "Same layout, nobody in the doorway. Only the doorway type differs, and only B's behavior changes.",
        "seed": 10013, "blind": None, "ped": False,
        "runs": [("B@blind", "B · blind doorway"), ("B@open", "B · open (glass) doorway")],
    },
]


def r(x, n=3):
    return round(float(x), n)


def geometry(layout):
    ss = np.linspace(-0.6, layout.length + 0.3, 300)
    gap = np.abs(ss - layout.door_s) < CLEAR_LONG
    walls = []
    for side in (1, -1):
        seg = []
        for s, g in zip(ss, gap):
            if side == -1 and g:
                if seg:
                    walls.append(seg)
                seg = []
                continue
            x, y = offset(layout, s, side * CORRIDOR_HALF_WIDTH)
            seg.append([r(x), r(y)])
        walls.append(seg)
    jambs = []
    for ds in (-CLEAR_LONG, CLEAR_LONG):
        a = offset(layout, layout.door_s + ds, -CORRIDOR_HALF_WIDTH)
        b = offset(layout, layout.door_s + ds, PED_START_Y - 0.3)
        jambs.append([[r(a[0]), r(a[1])], [r(b[0]), r(b[1])]])
    bumps = []
    for pos, _ in layout.bumps:
        a, b = offset(layout, pos, CORRIDOR_HALF_WIDTH), offset(layout, pos, -CORRIDOR_HALF_WIDTH)
        bumps.append([[r(a[0]), r(a[1])], [r(b[0]), r(b[1])]])
    gx, gy = offset(layout, layout.length, 0.0)
    lx, ly = offset(layout, layout.door_s, PED_START_Y - 0.6)
    return {"walls": walls, "jambs": jambs, "bumps": bumps, "goal": [r(gx), r(gy)],
            "door_label": [r(lx), r(ly)], "blind": bool(layout.door_blind)}


def make(spec):
    """(env, policy, sac_model or None, tray_mode)."""
    if spec.startswith("A_"):
        kind, v = spec.split(":")
        mode = "feedforward" if kind == "A_ff" else "fixed"
        env = DeliveryEnv(DeliveryConfig(tray_mode=mode))
        return env, PresetSpeed(env, float(v)), None, mode
    from stable_baselines3 import SAC

    meta = json.loads((Path(B_RUN) / "config.json").read_text())
    model = SAC.load(Path(B_RUN) / "best_model.zip", device="cpu")
    env = DeliveryEnv(DeliveryConfig(**meta["env"]))
    return env, (lambda obs: model.predict(obs, deterministic=True)[0]), model, meta["env"].get("tray_mode", "feedforward")


def q_value(model, obs, act):
    with torch.no_grad():
        o = torch.as_tensor(obs[None], dtype=torch.float32)
        a = torch.as_tensor(model.policy.scale_action(act)[None], dtype=torch.float32)
        qs = model.critic(o, a)
        return float(torch.min(torch.cat(qs, dim=1)))


def run(spec, sc):
    blind = sc["blind"]
    if "@" in spec:
        spec, kind = spec.split("@")
        blind = kind == "blind"
    layout, ped_sc, params = scenario(sc["seed"], blind, sc["ped"])
    env, policy, model, mode = make(spec)
    c = env.config
    obs, _ = env.reset(seed=sc["seed"], options={"layout": layout, "pedestrian": ped_sc, "params": params})
    sim = env.sim
    names = list(env.obs_index)
    frames, ret = [], 0.0

    def frame(act, terms, q):
        x, y, h = pose(layout, sim.s)
        ped = None
        if ped_sc.present and not sim.ped.gone:
            py = sim.ped.y if sim.ped.started else PED_START_Y
            px, pyy = offset(layout, layout.door_s, py)
            ped = [r(px), r(pyy), bool(sim.ped_visible())]
        tray = np.rad2deg(sim.tray_abs())
        cup = np.rad2deg(sim.cup.tilt)
        o = {n: [r(v) for v in np.atleast_1d(obs[env.obs_index[n]])] for n in names}
        return {
            "t": r(sim.t, 2), "x": r(x), "y": r(y), "h": r(h), "v": r(sim.v),
            "vt": r(DeliveryEnv.target_speed(act)) if act is not None else None,
            "a": [r(a) for a in act] if act is not None else None,
            "q": r(q, 2) if q is not None else None,
            "ped": ped, "eb": bool(sim.ebrake),
            "tray": [r(tray[0], 2), r(tray[1], 2)], "cup": [r(cup[0], 2), r(cup[1], 2)],
            "ratio": r(sim.step_max_ratio), "dd": r(sim.dist_to_door, 2),
            "terms": terms, "ret": r(ret, 2), "obs": o,
            "ev": "tipped" if sim.tipped else "collided" if sim.collided else "arrived" if sim.arrived else "",
        }

    frames.append(frame(None, None, None))
    while True:
        act = np.asarray(policy(obs), dtype=np.float32).reshape(env.n_act)
        q = q_value(model, obs, act) if model is not None else None
        s0 = sim.s
        obs, rew, term, trunc, info = env.step(act)
        phi_crit = sim.params.cup.critical_angle
        event = rew - (c.k_progress * (sim.s - s0) - c.k_time * c.control_dt
                       - c.w_risk * max(0.0, sim.step_max_ratio - c.risk_free) ** 2
                       - c.w_rock * sim.step_max_phi / phi_crit)
        terms = {
            "progress": r(c.k_progress * (sim.s - s0)),
            "time": r(-c.k_time * c.control_dt),
            "risk": r(-c.w_risk * max(0.0, sim.step_max_ratio - c.risk_free) ** 2),
            "rock": r(-c.w_rock * sim.step_max_phi / phi_crit),
            "event": r(event, 2),
        }
        ret += rew
        frames.append(frame(act, terms, q))
        if term or trunc:
            break
    outcome = "tipped over" if info["tipped"] else "collision" if info["collided"] else \
        f"delivered in {sim.t:.1f} s" if info["arrived"] else "timeout"
    return {"geom": geometry(layout), "frames": frames, "outcome": outcome, "mode": mode,
            "learned": model is not None, "obs_names": names}


def main():
    data = {"dt": DeliveryConfig().control_dt, "scenarios": []}
    for sc in SCENARIOS:
        runs = []
        for spec, label in sc["runs"]:
            rr = run(spec, sc)
            rr["label"] = label
            runs.append(rr)
            print(f"{sc['id']:6s} {label:28s} {rr['outcome']:22s} {len(rr['frames'])} frames")
        data["scenarios"].append({k: sc[k] for k in ("id", "title", "note")} | {"runs": runs})
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("window.DEMO = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    build_standalone()


def build_standalone(src: Path = Path("demo/index.html"), out: Path = Path("demo/delivery_demo.html")) -> None:
    """Inline data.js and the images into one HTML file that opens offline by double-click."""
    import base64

    html = src.read_text().replace('<script src="data.js"></script>', "<script>" + OUT.read_text() + "</script>")
    for img in sorted((src.parent / "img").iterdir()):
        mime = "image/png" if img.suffix == ".png" else "image/jpeg"
        b64 = base64.b64encode(img.read_bytes()).decode()
        html = html.replace(f'src="img/{img.name}"', f'src="data:{mime};base64,{b64}"')
    out.write_text(html)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

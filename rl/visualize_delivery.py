"""Animate controllers side by side on the same delivery scenario (simulator v1).

    python -m rl.visualize_delivery --seed 10013 \\
        --controller A_ff:1.2 --controller B:runs/groupB_s0 --out results/demo_10013.mp4

Controller specs:
    A_ff:<cruise>      group A, preset speed + feedforward tray
    A_fixed:<cruise>   preset speed + fixed tray (experiment 1)
    B:<run dir>        trained group B model
    C:<run dir>        trained group C model

The scenario (layout, pedestrian, physics) is the held-out test case of rl.evaluate_delivery with the
same seed (TEST_SEED + i). Each column shows a top-down map, side and rear views of tray and cup,
and the speed over time. Writes .mp4 (needs ffmpeg, e.g. `pip install imageio-ffmpeg`) or .gif.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from control.reference import PresetSpeed
from rl.evaluate_delivery import load_model
from sim.delivery import (
    CLEAR_LONG,
    CORRIDOR_HALF_WIDTH,
    PED_START_Y,
    DeliveryParams,
    Layout,
    PedestrianScenario,
)
from sim.delivery_env import DeliveryConfig, DeliveryEnv

ROBOT_L, ROBOT_W, PED_R = 0.40, 0.24, 0.25
COLORS = {"A": "#7f8c8d", "B": "#2c7fb8", "C": "#8e44ad"}


# ------------------------------------------------------------------ geometry
def pose(layout: Layout, s: float) -> tuple[float, float, float]:
    """(x, y, heading) of the path point at arc length s (start at the origin, heading +x)."""
    R, sign, l1 = layout.radius, layout.turn_sign, layout.l1
    if s < l1:
        return s, 0.0, 0.0
    if s < layout.turn_end:
        phi = (s - l1) / R
        return l1 + R * math.sin(phi), sign * (R - R * math.cos(phi)), sign * phi
    return l1 + R, sign * R + sign * (s - layout.turn_end), sign * math.pi / 2


def offset(layout: Layout, s: float, lateral: float) -> tuple[float, float]:
    x, y, h = pose(layout, s)
    return x - lateral * math.sin(h), y + lateral * math.cos(h)


# ------------------------------------------------------------------ recording
def make_controller(spec: str):
    kind, arg = spec.split(":", 1)
    if kind in ("A_ff", "A_fixed"):
        env = DeliveryEnv(DeliveryConfig(tray_mode="feedforward" if kind == "A_ff" else "fixed"))
        tray = "feedforward tray" if kind == "A_ff" else "fixed tray"
        return f"A: preset {float(arg):.1f} m/s, {tray}", "A", env, PresetSpeed(env, float(arg))
    name, env, policy = load_model(arg)
    label = "B: learned speed, feedforward tray" if kind == "B" else "C: learned speed + tray"
    return label, kind, env, policy


def scenario(seed: int, blind: bool | None, ped: bool | None):
    from rl.evaluate_delivery import TEST_SEED, test_cases

    layout, ped_sc, params = test_cases(seed - TEST_SEED + 1)[-1][1:]
    if blind is not None:
        layout = replace(layout, door_blind=blind)
    if ped is not None:
        ped_sc = replace(ped_sc, present=ped)
    return layout, ped_sc, params


def record(env: DeliveryEnv, policy, seed: int, layout: Layout, ped: PedestrianScenario, params: DeliveryParams):
    obs, _ = env.reset(seed=seed, options={"layout": layout, "pedestrian": ped, "params": params})
    if hasattr(policy, "reset"):
        policy.reset()
    frames = []

    def snap():
        sim = env.sim
        frames.append({
            "t": sim.t, "s": sim.s, "v": sim.v, "ped_y": sim.ped.y, "ped_active": sim.ped.active,
            "ped_started": sim.ped.started, "ped_gone": sim.ped.gone, "visible": sim.ped_visible(),
            "ebrake": sim.ebrake, "tray": sim.tray_abs().copy(), "cup": sim.cup.tilt.copy(),
            "tipped": sim.tipped, "collided": sim.collided, "arrived": sim.arrived,
        })

    snap()
    while True:
        obs, _, term, trunc, info = env.step(policy(obs))
        snap()
        if term or trunc:
            return frames, info


# ------------------------------------------------------------------ drawing
def draw_map(ax, layout: Layout):
    ss = np.linspace(-0.6, layout.length + 0.3, 600)
    gap = np.abs(ss - layout.door_s) < CLEAR_LONG
    for side in (1, -1):
        pts = np.array([offset(layout, s, side * CORRIDOR_HALF_WIDTH) for s in ss])
        if side == -1:
            pts[gap] = np.nan  # doorway opening on the right-hand wall
        ax.plot(pts[:, 0], pts[:, 1], color="0.25", lw=2)
    # Doorway jambs: solid walls (blind) or glass (open) between the corridor and the side room.
    style = dict(color="0.25", lw=2) if layout.door_blind else dict(color="#5dade2", lw=1.5, ls="--")
    for ds in (-CLEAR_LONG, CLEAR_LONG):
        a = offset(layout, layout.door_s + ds, -CORRIDOR_HALF_WIDTH)
        b = offset(layout, layout.door_s + ds, PED_START_Y - 0.3)
        ax.plot([a[0], b[0]], [a[1], b[1]], **style)
    label = "blind doorway" if layout.door_blind else "open (glass) doorway"
    lx, ly = offset(layout, layout.door_s, PED_START_Y - 0.6)
    ax.text(lx, ly, label, ha="center", va="center", fontsize=7, color="0.3")
    for pos, _ in layout.bumps:
        a, b = offset(layout, pos, CORRIDOR_HALF_WIDTH), offset(layout, pos, -CORRIDOR_HALF_WIDTH)
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#d4ac0d", lw=3, alpha=0.6, solid_capstyle="butt")
    gx, gy = offset(layout, layout.length, 0.0)
    ax.plot(gx, gy, marker="*", ms=14, color="#27ae60")
    ax.text(gx, gy, "  room", fontsize=7, color="#27ae60", va="center")
    ax.set_aspect("equal")
    ax.axis("off")


def robot_polygon(layout: Layout, s: float) -> np.ndarray:
    x, y, h = pose(layout, s)
    c, si = math.cos(h), math.sin(h)
    corners = [(ROBOT_L / 2, ROBOT_W / 2), (-ROBOT_L / 2, ROBOT_W / 2), (-ROBOT_L / 2, -ROBOT_W / 2), (ROBOT_L / 2, -ROBOT_W / 2)]
    return np.array([(x + cx * c - cy * si, y + cx * si + cy * c) for cx, cy in corners])


def tray_cup_polygons(tray_angle: float, cup_tilt: float, r: float, h: float):
    """Side view: tray line and cup outline. Positive tray angle = front edge (+x) down."""
    L = 0.10
    rot = lambda pts, a, o=(0.0, 0.0): np.array([(o[0] + (px - o[0]) * math.cos(a) - (py - o[1]) * math.sin(a),
                                                  o[1] + (px - o[0]) * math.sin(a) + (py - o[1]) * math.cos(a))
                                                 for px, py in pts])
    tray = rot([(-L, 0.0), (L, 0.0)], -tray_angle)
    cup = np.array([(-r, 0.0), (r, 0.0), (r * 1.15, 2 * h), (-r * 1.15, 2 * h)])
    if cup_tilt != 0.0:  # rock about the base edge on the side it tips toward
        edge = (r, 0.0) if cup_tilt > 0 else (-r, 0.0)
        cup = rot(cup, -cup_tilt, edge)
    return tray, rot(cup, -tray_angle)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=10013)
    p.add_argument("--controller", action="append", required=True)
    p.add_argument("--blind", choices=["yes", "no"], default=None, help="override the doorway type")
    p.add_argument("--pedestrian", choices=["yes", "no"], default=None, help="override pedestrian presence")
    p.add_argument("--speedup", type=float, default=1.0, help="playback speed")
    p.add_argument("--out", default=None)
    p.add_argument("--snapshot", type=float, default=None,
                   help="time of the still image (default: first episode end among the controllers)")
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.patches import Circle, Polygon

    blind = None if args.blind is None else args.blind == "yes"
    ped = None if args.pedestrian is None else args.pedestrian == "yes"
    layout, ped_sc, params = scenario(args.seed, blind, ped)
    runs = []
    for spec in args.controller:
        label, kind, env, policy = make_controller(spec)
        frames, info = record(env, policy, args.seed, layout, ped_sc, params)
        runs.append((label, kind, frames, info))
        outcome = "collision" if info["collided"] else "tipped" if info["tipped"] else "delivered" if info["arrived"] else "timeout"
        print(f"{label}: {outcome} at t = {frames[-1]['t']:.1f} s")

    n = len(runs)
    cup_r, cup_h = params.cup.radius, params.cup.com_height
    t_end = max(r[2][-1]["t"] for r in runs) + 1.0
    fig = plt.figure(figsize=(5.0 * n, 7.2))
    gs = fig.add_gridspec(3, 2 * n, height_ratios=[4.2, 1.3, 1.5], hspace=0.35, wspace=0.45)
    art = []
    for i, (label, kind, frames, _) in enumerate(runs):
        color = COLORS[kind]
        ax = fig.add_subplot(gs[0, 2 * i: 2 * i + 2])
        draw_map(ax, layout)
        ax.set_title(label, fontsize=10, color=color, fontweight="bold")
        robot = Polygon(robot_polygon(layout, 0.0), closed=True, fc=color, ec="k", lw=1, zorder=5)
        ax.add_patch(robot)
        pedc = Circle((0, 0), PED_R, fc="0.8", ec="0.4", lw=1, zorder=4, visible=False)
        ax.add_patch(pedc)
        trail, = ax.plot([], [], color=color, lw=1, alpha=0.5)
        status = ax.text(0.02, 0.02, "", transform=ax.transAxes, va="bottom", fontsize=9, family="monospace",
                         bbox=dict(fc="w", ec="0.8", alpha=0.9), zorder=8)
        banner = ax.text(0.5, 0.5, "", transform=ax.transAxes, ha="center", va="center", fontsize=16,
                         fontweight="bold", color="w", bbox=dict(fc="none", ec="none"), zorder=10)

        views = []
        for j, title in enumerate(("side view: pitch", "rear view: roll")):
            axv = fig.add_subplot(gs[1, 2 * i + j])
            axv.set_xlim(-0.13, 0.13)
            axv.set_ylim(-0.04, 0.2)
            axv.set_aspect("equal")
            axv.set_xticks([])
            axv.set_yticks([])
            axv.set_title(title, fontsize=7)
            tray_line, = axv.plot([], [], color="0.2", lw=3)
            cup = Polygon(np.zeros((4, 2)), closed=True, fc="#aed6f1", ec="#2471a3", lw=1)
            axv.add_patch(cup)
            ang = axv.text(0.03, 0.92, "", transform=axv.transAxes, fontsize=6, va="top")
            views.append((tray_line, cup, ang))

        axs = fig.add_subplot(gs[2, 2 * i: 2 * i + 2])
        axs.set_xlim(0, t_end)
        axs.set_ylim(0, 1.3)
        axs.set_xlabel("time (s)", fontsize=8)
        axs.set_ylabel("speed (m/s)", fontsize=8)
        axs.tick_params(labelsize=7)
        axs.grid(alpha=0.3)
        speed_line, = axs.plot([], [], color=color)
        art.append((frames, robot, pedc, trail, status, banner, views, speed_line))

    dt = 0.04
    n_frames = int(round(t_end / dt / args.speedup))

    def update(k):
        t = k * dt * args.speedup
        for frames, robot, pedc, trail, status, banner, views, speed_line in art:
            idx = min(math.ceil(t / dt - 1e-6), len(frames) - 1)  # the last frame ends mid-step
            f = frames[idx]
            robot.set_xy(robot_polygon(layout, f["s"]))
            robot.set_edgecolor("red" if f["ebrake"] else "k")
            robot.set_linewidth(3 if f["ebrake"] else 1)
            if ped_sc.present and not f["ped_gone"]:
                y = f["ped_y"] if f["ped_started"] else PED_START_Y
                pedc.center = offset(layout, layout.door_s, y)
                pedc.set_visible(True)
                pedc.set_facecolor("#e67e22" if f["visible"] else "0.85")
            else:
                pedc.set_visible(False)
            pts = np.array([pose(layout, fr["s"])[:2] for fr in frames[: idx + 1: 3]])
            trail.set_data(pts[:, 0], pts[:, 1])
            flags = "EMERGENCY BRAKE" if f["ebrake"] else ""
            status.set_text(f"t = {f['t']:5.1f} s\nv = {f['v']:4.2f} m/s\n{flags}")
            status.set_color("red" if f["ebrake"] else "k")
            end = "COLLISION" if f["collided"] else "CUP TIPPED" if f["tipped"] else "DELIVERED" if f["arrived"] else ""
            banner.set_text(end)
            banner.get_bbox_patch().set_facecolor({"COLLISION": "#c0392b", "CUP TIPPED": "#c0392b",
                                                  "DELIVERED": "#27ae60"}.get(end, "none"))
            for j, (tray_line, cup, ang) in enumerate(views):
                tray, cup_poly = tray_cup_polygons(f["tray"][j], f["cup"][j], cup_r, cup_h)
                tray_line.set_data(tray[:, 0], tray[:, 1])
                cup.set_xy(cup_poly)
                cup.set_facecolor("#f5b7b1" if f["tipped"] else "#aed6f1")
                ang.set_text(f"tray {np.degrees(f['tray'][j]):+5.1f}°\ncup  {np.degrees(f['cup'][j]):+5.1f}°")
            speed_line.set_data([fr["t"] for fr in frames[: idx + 1]], [fr["v"] for fr in frames[: idx + 1]])
        return []

    fig.suptitle(f"Test case {args.seed}: same corridor, pedestrian and physics for every controller "
                 f"(orange pedestrian = visible to the robot)", fontsize=9)
    anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=1000 * dt)
    out = Path(args.out or f"results/demo_{args.seed}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = round(1 / dt)
    if out.suffix == ".mp4":
        try:
            import imageio_ffmpeg

            matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
        anim.save(out, writer=animation.FFMpegWriter(fps=fps, bitrate=2500), dpi=110)
    else:
        anim.save(out, writer=animation.PillowWriter(fps=fps // 2), dpi=70)
    t_snap = args.snapshot if args.snapshot is not None else min(r[2][-1]["t"] for r in runs)
    update(min(n_frames - 1, math.ceil(t_snap / dt / args.speedup - 1e-6)))
    fig.savefig(out.with_suffix(".png"), dpi=110)
    print(f"Wrote {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()

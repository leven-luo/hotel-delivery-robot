"""Gymnasium environment for the closed-loop delivery task (simulator v1).

Groups (README, experiment 2):
    A  preset speed profile + feedforward tray      -> no learning, see control/reference.py
    B  learned speed + the same feedforward tray     -> DeliveryEnv(DeliveryConfig(tray_mode="feedforward"))
    C  learned speed + learned tray                   -> tray_mode="residual" (correction on top of the
                                                         feedforward) or "learned" (absolute tray angles)

Action (in [-1, 1]):
    a[0]      target speed, v_target = (a[0] + 1) / 2 * V_MAX
    a[1:3]    (groups C only) tray pitch/roll: residual -> a * residual_scale * max_tilt added to the
              feedforward; learned -> a * max_tilt

Observation (quantities the real robot can measure or knows from its map; no time index):
    speed (1), IMU acceleration in g (3), chassis tilt (2), tray tilt (2), cup tilt relative to the tray (2),
    previous action, distance to the next doorway (1), doorway is blind (1), distance to goal (1),
    path curvature preview (5), bump distance from the forward ToF sensor (1),
    pedestrian: visible flag, longitudinal distance, lateral position, lateral speed (4), emergency brake on (1)
Pedestrian features are zero unless the pedestrian is currently visible.

Reward per control step:
    k_progress * ds - k_time * dt - w_risk * max(0, ratio - risk_free)^2 - w_rock * phi / phi_crit
    - w_smooth * |delta tray action|^2
with ratio = (|p_t| / p_n) / (r / h), the quasi-static tipping margin used by 1.0. Events end the episode:
arrival +arrival_bonus, tip-over -tip_penalty, collision -collision_penalty, timeout -timeout_penalty.
The episode info records the tip label, first-tip time, collision, arrival, delivery time and more.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .delivery import (
    SENSOR_RANGE,
    V_MAX,
    DeliveryParams,
    DeliverySim,
    Layout,
    PedestrianScenario,
)
from .dynamics import G

CURV_PREVIEW = (0.0, 0.5, 1.0, 1.5, 2.0)  # m ahead
DOOR_RANGE = 6.0  # m, doorway distance is clipped to this (1.0 = none ahead)
GOAL_RANGE = 15.0  # m
TOF_RANGE = 0.5  # m


@dataclass
class DeliveryConfig:
    tray_mode: str = "residual"  # feedforward (group B), residual or learned (group C), fixed
    control_dt: float = 0.04  # 25 Hz policy
    max_tilt_deg: float = 15.0
    residual_scale: float = 0.3
    p_pedestrian: float = 0.5
    p_blind: float = 0.5
    randomize_physics: bool = True
    time_limit: float = 60.0
    imu_noise: float = 0.05  # m/s^2
    angle_noise_deg: float = 0.3
    k_progress: float = 1.0
    k_time: float = 0.5
    w_risk: float = 1.0
    risk_free: float = 0.7
    w_rock: float = 1.0
    w_smooth: float = 0.2
    arrival_bonus: float = 10.0
    tip_penalty: float = 50.0
    collision_penalty: float = 50.0
    timeout_penalty: float = 20.0


class DeliveryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: DeliveryConfig | None = None):
        super().__init__()
        self.config = c = config or DeliveryConfig()
        assert c.tray_mode in ("fixed", "feedforward", "residual", "learned"), c.tray_mode
        self.learn_tray = c.tray_mode in ("residual", "learned")
        self.n_act = 3 if self.learn_tray else 1
        self.max_tilt = np.deg2rad(c.max_tilt_deg)

        layout = [
            ("speed", 1), ("acc", 3), ("chassis_tilt", 2), ("tray_tilt", 2), ("cup_tilt", 2),
            ("prev_action", self.n_act), ("door_dist", 1), ("door_blind", 1), ("goal_dist", 1),
            ("curvature", len(CURV_PREVIEW)), ("bump_dist", 1), ("ped", 4), ("ebrake", 1),
        ]
        self.obs_index: dict[str, slice] = {}
        start = 0
        for name, size in layout:
            self.obs_index[name] = slice(start, start + size)
            start += size
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(start,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n_act,), dtype=np.float32)
        self.sim: DeliverySim | None = None
        self._prev_action = np.zeros(self.n_act)

    # ------------------------------------------------------------------ episode
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        c, rng, options = self.config, self.np_random, options or {}
        layout = options.get("layout") or Layout.sample(rng, door_blind=bool(rng.random() < c.p_blind))
        ped = options.get("pedestrian") or PedestrianScenario.sample(rng, p_present=c.p_pedestrian)
        params = options.get("params")
        if params is None:
            params = DeliveryParams.sample(rng, c.max_tilt_deg) if c.randomize_physics else DeliveryParams()
        params.servo.max_angle_deg = c.max_tilt_deg
        self.sim = DeliverySim(layout, ped, params, tray_mode=c.tray_mode, imu_noise=c.imu_noise,
                               rng=rng, time_limit=c.time_limit)
        self._prev_action = np.zeros(self.n_act)
        return self._observe(), self._info()

    def step(self, action):
        assert self.sim is not None, "call reset() first"
        c, sim = self.config, self.sim
        action = np.clip(np.asarray(action, dtype=float).reshape(self.n_act), -1.0, 1.0)
        s0 = sim.s
        sim.advance(self.target_speed(action), self.tray_command(action), c.control_dt)

        phi_crit = sim.params.cup.critical_angle
        reward = (
            c.k_progress * (sim.s - s0)
            - c.k_time * c.control_dt
            - c.w_risk * max(0.0, sim.step_max_ratio - c.risk_free) ** 2
            - c.w_rock * sim.step_max_phi / phi_crit
        )
        if self.learn_tray:
            reward -= c.w_smooth * float(np.sum((action[1:] - self._prev_action[1:]) ** 2))
        if sim.arrived:
            reward += c.arrival_bonus
        if sim.tipped:
            reward -= c.tip_penalty
        if sim.collided:
            reward -= c.collision_penalty
        if sim.timeout:
            reward -= c.timeout_penalty
        self._prev_action = action

        terminated = sim.tipped or sim.collided or sim.arrived
        truncated = sim.timeout and not terminated
        return self._observe(), float(reward), terminated, truncated, self._info()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def target_speed(action: np.ndarray) -> float:
        return float((action[0] + 1.0) / 2.0 * V_MAX)

    @staticmethod
    def speed_action(v_target: float) -> float:
        return float(np.clip(2.0 * v_target / V_MAX - 1.0, -1.0, 1.0))

    def tray_command(self, action: np.ndarray) -> np.ndarray | None:
        c = self.config
        if c.tray_mode == "residual":
            return action[1:3] * c.residual_scale * self.max_tilt
        if c.tray_mode == "learned":
            return action[1:3] * self.max_tilt
        return None

    def _observe(self) -> np.ndarray:
        c, sim, rng = self.config, self.sim, self.np_random
        lay = sim.layout
        an = np.deg2rad(c.angle_noise_deg)
        acc = np.array([sim.a_x, sim.a_y, sim.a_z]) + rng.normal(0.0, c.imu_noise, 3)

        d_door = sim.dist_to_door
        door_ahead = d_door > -1.0
        bump_ahead = [pos - (sim.s + 0.1) for pos, _ in lay.bumps if pos - (sim.s + 0.1) >= 0.0]
        ped = np.zeros(4)
        if sim.ped_visible():
            ped = np.array([1.0, d_door / SENSOR_RANGE, sim.ped.y, sim.ped.vy])

        parts = {
            "speed": [sim.v / V_MAX + rng.normal(0.0, 0.01)],
            "acc": acc / G,
            "chassis_tilt": sim.chassis_tilt() + rng.normal(0.0, an, 2),
            "tray_tilt": sim.tray_abs() + rng.normal(0.0, an, 2),
            "cup_tilt": sim.cup.tilt + rng.normal(0.0, an, 2),
            "prev_action": self._prev_action,
            "door_dist": [min(d_door, DOOR_RANGE) / DOOR_RANGE if door_ahead else 1.0],
            "door_blind": [float(lay.door_blind and door_ahead)],
            "goal_dist": [min(sim.dist_to_goal, GOAL_RANGE) / GOAL_RANGE],
            "curvature": [lay.curvature(sim.s + d) * 0.5 for d in CURV_PREVIEW],
            "bump_dist": [min(min(bump_ahead, default=TOF_RANGE), TOF_RANGE) / TOF_RANGE],
            "ped": ped,
            "ebrake": [float(sim.ebrake)],
        }
        return np.concatenate([np.asarray(parts[name], dtype=float).ravel() for name in self.obs_index]).astype(np.float32)

    def _info(self) -> dict[str, Any]:
        sim = self.sim
        return {
            "tipped": sim.tipped,
            "t_first_tip": sim.t_tip,
            "collided": sim.collided,
            "arrived": sim.arrived,
            "timeout": sim.timeout,
            "success": sim.arrived and not sim.tipped and not sim.collided,
            "delivery_time": sim.t if sim.arrived else None,
            "risk_exceeded": sim.risk_exceeded,
            "slip_risk": sim.cup.slip_risk,
            "ebrake_count": sim.ebrake_count,
            "ped_present": sim.ped.sc.present,
            "door_blind": sim.layout.door_blind,
            "s": sim.s,
            "v": sim.v,
            "dist_to_door": sim.dist_to_door,
        }

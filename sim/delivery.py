"""Closed-loop delivery simulator: corridor, one doorway, pedestrian, speed loop, tray, cup.

Unlike v0 (``sim/core.py``), the trajectory is not precomputed: every control
step the policy sends a target speed, and

    target speed -> low-level speed loop (acceleration limits, drive lag)
                 -> speed, position along the route
                 -> doorway distance, pedestrian visibility, collision, arrival

The route is a corridor with one 90-degree turn and one doorway. Steering is
handled by a separate path follower, so the robot stays on the corridor
centreline. At the doorway a pedestrian may step out across the corridor. A
*blind* doorway hides the pedestrian until they are in the corridor; an *open*
doorway (the matched control case) shows them earlier. Pedestrian timing is the
same in both cases, only visibility differs.

Rules shared by every controller (they are part of the robot, not the policy):
  * speed loop: a_cmd = clip(K_V (v_target - v), -A_DEC, A_ACC), drive lag MOTOR_TAU
  * docking: target speed is capped so the robot can stop at the room door at A_DOCK
  * emergency brake: if a *visible* pedestrian is in or about to enter the
    robot's lane and the stopping distance at A_EBRAKE (plus reaction margin)
    reaches them, the speed command is overridden with A_EBRAKE braking.
No doorway speed limit is imposed: slowing at blind doorways is what we test.

Physics runs at PHYS_DT; the tray feedforward runs at the same rate (inner loop
on the tray microcontroller); the policy runs at the control rate of the env.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .cup import CupModel, CupParams, tray_pseudo_gravity
from .dynamics import G, ServoModel, ServoParams

PHYS_DT = 0.005  # s
V_MAX = 1.2  # m/s, chassis top speed used in the simulator
A_ACC = 1.5  # m/s^2, speed-loop acceleration limit
A_DEC = 2.0  # m/s^2, speed-loop deceleration limit (normal driving)
A_EBRAKE = 4.0  # m/s^2, emergency braking
A_DOCK = 0.8  # m/s^2, braking used for the docking speed cap
K_V = 3.0  # 1/s, speed-loop gain
REACTION_TIME = 0.1  # s, perception + braking latency used by the emergency-brake rule
WHEELBASE = 0.20  # m
SUSPENSION_HZ = 4.0
SUSPENSION_DAMPING = 0.5

CORRIDOR_HALF_WIDTH = 0.8  # m; the doorway opens at y = -CORRIDOR_HALF_WIDTH
LANE_HALF_WIDTH = 0.37  # m, robot half width (0.12) + pedestrian radius (0.25)
CLEAR_LONG = 0.45  # m, robot half length (0.20) + pedestrian radius (0.25)
PED_START_Y = -2.0  # m, where the pedestrian starts walking toward the corridor
PED_EXIT_Y = 1.1  # m, pedestrian leaves through the opposite side
SENSOR_RANGE = 5.0  # m, pedestrian detection range along the corridor
THREAT_Y = -1.0  # m, a visible pedestrian beyond this lateral position counts for the brake rule


# ---------------------------------------------------------------------- layout
@dataclass(frozen=True)
class Layout:
    """Corridor with one turn: straight l1, 90-degree arc of radius R, straight l2."""

    l1: float = 6.0
    radius: float = 0.7
    turn_sign: float = 1.0  # +1 left turn, -1 right turn
    l2: float = 4.0
    door_s: float = 3.5  # doorway position along the path (on a straight part)
    door_blind: bool = True
    bumps: tuple[tuple[float, float], ...] = ()  # (position, height) of threshold strips

    @property
    def turn_start(self) -> float:
        return self.l1

    @property
    def turn_end(self) -> float:
        return self.l1 + self.radius * math.pi / 2

    @property
    def length(self) -> float:
        return self.turn_end + self.l2

    def curvature(self, s: float) -> float:
        return self.turn_sign / self.radius if self.turn_start <= s < self.turn_end else 0.0

    def ground_height(self, x: float) -> float:
        z = 0.0
        for pos, height in self.bumps:
            u = (x - pos) / 0.10
            if 0.0 <= u <= 1.0:
                z += height * math.sin(math.pi * u)
        return z

    @classmethod
    def sample(cls, rng: np.random.Generator, door_blind: bool | None = None, n_bumps: int | None = None) -> "Layout":
        l1, l2 = float(rng.uniform(4.0, 8.0)), float(rng.uniform(3.0, 6.0))
        radius = float(rng.uniform(0.5, 0.9))
        turn_sign = float(rng.choice([-1.0, 1.0]))
        turn_end = l1 + radius * math.pi / 2
        # Doorway on a straight part: >= 2 m from the start, >= 1 m from the turn, >= 1.5 m before the goal.
        options = [(2.0, l1 - 1.0), (turn_end + 1.0, turn_end + l2 - 1.5)]
        options = [(a, b) for a, b in options if b > a]
        lo, hi = options[int(rng.integers(len(options)))]
        door_s = float(rng.uniform(lo, hi))
        if door_blind is None:
            door_blind = bool(rng.random() < 0.5)
        if n_bumps is None:
            n_bumps = int(rng.integers(0, 3))
        length = turn_end + l2
        bumps = tuple(
            (float(rng.uniform(0.5, length - 0.5)), float(rng.uniform(0.004, 0.012))) for _ in range(n_bumps)
        )
        return cls(l1=l1, radius=radius, turn_sign=turn_sign, l2=l2, door_s=door_s, door_blind=door_blind, bumps=bumps)


# ------------------------------------------------------------------ pedestrian
@dataclass(frozen=True)
class PedestrianScenario:
    present: bool = False
    trigger_dist: float = 3.0  # starts walking when the robot is this far before the doorway, m
    speed: float = 1.1  # m/s
    pause_y: float | None = None  # stops in the corridor at this lateral position ...
    pause_time: float = 0.0  # ... for this long, s

    @classmethod
    def sample(cls, rng: np.random.Generator, p_present: float = 0.5, present: bool | None = None) -> "PedestrianScenario":
        if present is None:
            present = bool(rng.random() < p_present)
        pause = rng.random() < 0.3
        return cls(
            present=present,
            trigger_dist=float(rng.uniform(1.5, 4.0)),
            speed=float(rng.uniform(0.8, 1.4)),
            pause_y=float(rng.uniform(-0.3, 0.3)) if pause else None,
            pause_time=float(rng.uniform(0.5, 2.0)) if pause else 0.0,
        )


class Pedestrian:
    def __init__(self, scenario: PedestrianScenario):
        self.sc = scenario
        self.y = PED_START_Y
        self.started = False
        self.gone = not scenario.present
        self.paused_for = 0.0
        self.vy = 0.0

    def step(self, dist_to_door: float, dt: float) -> None:
        if self.gone:
            return
        if not self.started:
            if dist_to_door <= self.sc.trigger_dist:
                self.started = True
            else:
                return
        sc = self.sc
        if sc.pause_y is not None and self.y >= sc.pause_y and self.paused_for < sc.pause_time:
            self.paused_for += dt
            self.vy = 0.0
            return
        self.vy = sc.speed
        self.y += sc.speed * dt
        if self.y > PED_EXIT_Y:
            self.gone = True

    @property
    def active(self) -> bool:
        return self.started and not self.gone


# --------------------------------------------------------------------- physics
@dataclass
class DeliveryParams:
    cup: CupParams = field(default_factory=CupParams)
    servo: ServoParams = field(default_factory=lambda: ServoParams(time_constant=0.05, max_rate_deg_s=300.0,
                                                                   delay_steps=4, max_angle_deg=15.0))
    motor_tau: float = 0.12  # s, drive lag between commanded and actual acceleration
    susp_gain: float = 0.01  # rad of chassis tilt per m/s^2 (squat / dive / body roll)
    # Robustness tests only (never randomized in training, unknown to the robot):
    floor_mu: float | None = None  # tire-floor friction coefficient; None = no traction limit
    wet_patch: tuple[float, float, float] | None = None  # (start s, end s, friction) of a slippery patch
    brake_in_zone: bool = True  # False: no emergency brake once the robot front is inside the doorway zone
    ff_preview: bool = True  # False: feedforward from the filtered IMU only, as in the ESP32 firmware

    @classmethod
    def sample(cls, rng: np.random.Generator, max_tilt_deg: float = 15.0) -> "DeliveryParams":
        return cls(
            cup=CupParams.sample(rng),
            servo=ServoParams(
                time_constant=float(rng.uniform(0.03, 0.08)),
                max_rate_deg_s=float(rng.uniform(200.0, 400.0)),
                delay_steps=int(rng.integers(2, 7)),  # 10-30 ms at PHYS_DT
                max_angle_deg=max_tilt_deg,
            ),
            motor_tau=float(rng.uniform(0.08, 0.16)),
            susp_gain=float(rng.uniform(0.005, 0.015)),
        )


TRAY_MODES = ("fixed", "feedforward", "residual", "learned")


class DeliverySim:
    """One delivery run. ``advance`` moves the simulation by one control step."""

    def __init__(self, layout: Layout, ped: PedestrianScenario, params: DeliveryParams | None = None,
                 tray_mode: str = "feedforward", imu_noise: float = 0.05, rng: np.random.Generator | None = None,
                 time_limit: float = 60.0):
        assert tray_mode in TRAY_MODES, tray_mode
        self.layout, self.params, self.tray_mode = layout, params or DeliveryParams(), tray_mode
        self.ped = Pedestrian(ped)
        self.cup = CupModel(self.params.cup)
        self.servo = ServoModel(self.params.servo, PHYS_DT)
        self.max_angle = self.params.servo.max_angle
        self.rng = rng or np.random.default_rng(0)
        self.imu_noise = imu_noise
        self.time_limit = time_limit

        self.t = 0.0
        self.s = 0.0
        self.v = 0.0
        self.a_x = 0.0  # actual longitudinal acceleration
        self.a_cmd = 0.0
        self.kappa = 0.0  # curvature actually followed (lags the path through the steering)
        self.a_y = 0.0
        self.a_z = 0.0
        self.heave = [0.0, 0.0]  # suspension state (z, z_dot)
        self.pitch_s = [0.0, 0.0]  # suspension-filtered bump pitch (angle, rate)
        self.ebrake = False
        self.ebrake_count = 0
        self.acc_filt = np.zeros(3)  # low-passed IMU acceleration used by the feedforward
        self.servo_cmd = np.zeros(2)

        self.tipped = self.collided = self.arrived = self.timeout = False
        self.t_tip: float | None = None
        self.risk_exceeded = False  # quasi-static criterion |p_t|/p_n > r/h was reached at least once
        self.step_max_ratio = 0.0
        self.step_max_phi = 0.0

    # ------------------------------------------------------------ geometry
    @property
    def dist_to_door(self) -> float:
        return self.layout.door_s - self.s

    @property
    def dist_to_goal(self) -> float:
        return self.layout.length - self.s

    @property
    def done(self) -> bool:
        return self.tipped or self.collided or self.arrived or self.timeout

    def ped_visible(self) -> bool:
        ped = self.ped
        if not ped.active:
            return False
        d = self.dist_to_door
        if not -CLEAR_LONG <= d <= SENSOR_RANGE:
            return False
        return (not self.layout.door_blind) or ped.y > -CORRIDOR_HALF_WIDTH

    def chassis_tilt(self) -> np.ndarray:
        g = self.params.susp_gain
        return np.array([-g * self.a_x + self.pitch_s[0], -g * self.a_y])

    def tray_abs(self) -> np.ndarray:
        return self.chassis_tilt() + self.servo.angle

    def docking_cap(self) -> float:
        # Margin for the speed-loop and drive lag (~ v * (1/K_V + motor lag)) so the robot stops at the door.
        d = self.dist_to_goal - 0.03 - self.v * (1.0 / K_V + 0.12)
        return math.sqrt(2.0 * A_DOCK * max(0.0, d))

    # ------------------------------------------------------------ control rules
    def _ebrake_needed(self) -> bool:
        if not self.ped_visible():
            return False
        y = self.ped.y
        if not THREAT_Y < y < LANE_HALF_WIDTH + 0.2:
            return False
        gap = self.dist_to_door - CLEAR_LONG
        if gap < -2 * CLEAR_LONG:  # already past
            return False
        if gap <= 0.0 and not self.params.brake_in_zone:  # stopping here would block the pedestrian's path
            return False
        stop = self.v * self.v / (2 * A_EBRAKE) + self.v * REACTION_TIME + 0.15
        return gap <= stop

    def traction_limit(self) -> float:
        """Largest horizontal acceleration the floor supports at the current position, m/s^2."""
        mu = self.params.floor_mu
        patch = self.params.wet_patch
        if patch is not None and patch[0] <= self.s <= patch[1]:
            mu = patch[2]
        return math.inf if mu is None else mu * G

    def feedforward_command(self) -> np.ndarray:
        """Inner-loop gravity feedforward: servo angle that aligns the cup with g - a.

        Uses the filtered IMU plus a short prediction (the speed loop knows its own
        acceleration command and the path follower knows the curvature ahead) to
        cover the servo lag.
        """
        lead = self.params.servo.time_constant + self.params.servo.delay_steps * PHYS_DT
        tau = 0.12  # nominal drive lag (the true one is randomized)
        a_x = self.acc_filt[0] + (self.a_cmd - self.acc_filt[0]) * (1.0 - math.exp(-lead / tau))
        v_ahead = max(0.0, self.v + self.a_x * lead)
        a_y = v_ahead * v_ahead * self.layout.curvature(self.s + self.v * lead)
        if not self.params.ff_preview:
            a_x, a_y = self.acc_filt[0], self.acc_filt[1]
        a_z = self.acc_filt[2]
        target = np.arctan2(np.array([a_x, a_y]), G + a_z)
        meas_tilt = self.chassis_tilt() + self.rng.normal(0.0, np.deg2rad(0.3), 2)
        return target - meas_tilt

    # ------------------------------------------------------------ simulation
    def advance(self, v_target: float, tray_action: np.ndarray | None, control_dt: float) -> None:
        """Run the physics for one control step with a held target speed and tray action (rad)."""
        self.step_max_ratio = 0.0
        self.step_max_phi = 0.0
        n = max(1, round(control_dt / PHYS_DT))
        tray_action = np.zeros(2) if tray_action is None else np.asarray(tray_action, dtype=float)
        p = self.params
        dt = PHYS_DT
        alpha_drive = dt / p.motor_tau
        w = 2 * math.pi * SUSPENSION_HZ
        for _ in range(n):
            if self.done:
                break
            # Pedestrian and emergency brake.
            self.ped.step(self.dist_to_door, dt)
            if self._ebrake_needed():
                if not self.ebrake:
                    self.ebrake_count += 1
                self.ebrake = True
            else:
                self.ebrake = False

            # Speed loop.
            if self.ebrake:
                self.a_cmd = -A_EBRAKE if self.v > 0.0 else 0.0
            else:
                v_ref = min(max(0.0, v_target), V_MAX, self.docking_cap())
                self.a_cmd = min(A_ACC, max(-A_DEC, K_V * (v_ref - self.v)))
            if self.v <= 0.0 and self.a_cmd < 0.0:
                self.a_cmd = 0.0
            self.a_x += alpha_drive * (self.a_cmd - self.a_x)
            grip = self.traction_limit()
            if grip < math.inf:  # friction circle: cornering uses part of the available grip
                a_max = math.sqrt(max(0.0, grip * grip - self.a_y * self.a_y))
                self.a_x = min(a_max, max(-a_max, self.a_x))
            v_new = min(V_MAX, max(0.0, self.v + self.a_x * dt))
            a_long = (v_new - self.v) / dt
            self.s += 0.5 * (self.v + v_new) * dt
            self.v = v_new
            self.a_x = a_long if v_new in (0.0, V_MAX) else self.a_x
            self.kappa += alpha_drive * (self.layout.curvature(self.s) - self.kappa)
            self.a_y = self.v * self.v * self.kappa
            if grip < math.inf:
                self.a_y = min(grip, max(-grip, self.a_y))

            # Bumps -> heave acceleration and chassis pitch through the suspension.
            zf = self.layout.ground_height(self.s + WHEELBASE / 2)
            zr = self.layout.ground_height(self.s - WHEELBASE / 2)
            acc = w * w * (0.5 * (zf + zr) - self.heave[0]) - 2 * SUSPENSION_DAMPING * w * self.heave[1]
            self.heave[1] += acc * dt
            self.heave[0] += self.heave[1] * dt
            self.a_z = min(1.5 * G, max(-0.7 * G, acc))
            pitch_ground = -(zf - zr) / WHEELBASE
            pacc = w * w * (pitch_ground - self.pitch_s[0]) - 2 * SUSPENSION_DAMPING * w * self.pitch_s[1]
            self.pitch_s[1] += pacc * dt
            self.pitch_s[0] += self.pitch_s[1] * dt

            # IMU filter (used by the feedforward), then the tray.
            meas = np.array([self.a_x, self.a_y, self.a_z]) + self.rng.normal(0.0, self.imu_noise, 3)
            self.acc_filt += 0.2 * (meas - self.acc_filt)
            if self.tray_mode == "fixed":
                cmd = np.zeros(2)
            elif self.tray_mode == "learned":
                cmd = tray_action
            else:
                cmd = self.feedforward_command()
                if self.tray_mode == "residual":
                    cmd = cmd + tray_action
            self.servo_cmd = np.clip(cmd, -self.max_angle, self.max_angle)
            self.servo.step(self.servo_cmd)

            # Cup.
            pitch, roll = self.tray_abs()
            p_x, p_y, p_n = tray_pseudo_gravity(self.a_x, self.a_y, self.a_z, pitch, roll)
            self.cup.step(p_x, p_y, p_n, dt)
            self.step_max_ratio = max(self.step_max_ratio, self.cup.ratio)
            self.step_max_phi = max(self.step_max_phi, self.cup.phi)
            self.risk_exceeded |= self.cup.ratio > 1.0
            self.t += dt

            # Events.
            if self.cup.tipped:
                self.tipped, self.t_tip = True, self.t
            if self.ped.active and abs(self.ped.y) < LANE_HALF_WIDTH and abs(self.dist_to_door) < CLEAR_LONG:
                self.collided = True
            if self.dist_to_goal <= 0.0 or (self.dist_to_goal <= 0.15 and self.v < 0.05):
                self.arrived = True
            if self.t >= self.time_limit and not self.done:
                self.timeout = True


def preset_speed(layout: Layout, s: float, v_cruise: float, a_lat: float = 1.5, a_plan: float = 1.0) -> float:
    """Group A speed profile: cruise speed, slow for the turn (lateral limit a_lat), ignore doorways.

    The docking cap at the goal is applied by the robot for every controller.
    """
    v_turn = math.sqrt(a_lat * layout.radius)
    if s < layout.turn_start:
        v = min(v_cruise, math.sqrt(v_turn * v_turn + 2 * a_plan * (layout.turn_start - s)))
    elif s < layout.turn_end:
        v = min(v_cruise, v_turn)
    else:
        v = v_cruise
    return v

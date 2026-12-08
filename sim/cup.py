"""Freestanding tall cup on the tray: rigid-body rocking model and tip-over event.

The cup is a rigid cylinder (base radius ``r``, centre of mass at height ``h``)
standing on the tray. In the tray frame it feels a pseudo-gravity

    p = (g - a)  expressed in tray axes  ->  tangential part p_t (2,), normal part p_n

While |p_t| / p_n < r / h the cup stays flat. Beyond that it rocks about the
base edge in the direction of p_t (a Housner-type rocking block):

    I_o * phi'' = p_t . u * (h cos phi + r sin phi) - p_n * (r cos phi - h sin phi)

(per unit mass, ``u`` = rocking direction, ``I_o`` = inertia about the edge).
When the centre of mass passes over the edge (phi > atan(r / h)) the cup is
counted as tipped; this is the episode's tip-over event. Landing back on the
base loses energy (coefficient of restitution ``restitution``).

Simplifications (state them in the report): the water moves with the cup, the
cup sits at the tray centre (tray angular acceleration ignored), the base does
not slide (a slip-risk flag is logged when |p_t| / p_n > mu), and the rocking
plane is fixed for one excursion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class CupParams:
    radius: float = 0.026  # m, half of the base diameter (tall glass, ~5 cm base)
    com_height: float = 0.085  # m, centre of mass above the base (330 mL, ~17 cm tall)
    mu: float = 0.6  # static friction cup/tray mat, only used for the slip-risk flag
    restitution: float = 0.3  # angular velocity kept when the cup lands back on its base

    @property
    def critical_angle(self) -> float:
        return math.atan2(self.radius, self.com_height)

    @property
    def static_ratio(self) -> float:
        """|p_t| / p_n at which the flat cup starts to rock (= r / h)."""
        return self.radius / self.com_height

    @property
    def inertia_edge(self) -> float:
        """Moment of inertia about the base edge, per unit mass (solid cylinder of height 2h)."""
        r, h = self.radius, self.com_height
        return (3 * r * r + 4 * h * h) / 12 + r * r + h * h

    @classmethod
    def sample(cls, rng: np.random.Generator) -> "CupParams":
        return cls(
            radius=float(rng.uniform(0.023, 0.029)),
            com_height=float(rng.uniform(0.075, 0.095)),
            mu=float(rng.uniform(0.4, 0.8)),
            restitution=float(rng.uniform(0.1, 0.5)),
        )


def tray_pseudo_gravity(a_x: float, a_y: float, a_z: float, pitch: float, roll: float) -> tuple[float, float, float]:
    """Pseudo-gravity (g - a) in tray axes: (tangential x, tangential y, normal).

    Accelerations are in the horizontal body frame (x forward, y left, z up), the
    tray angles are absolute and positive when the tray leans *into* the
    acceleration (front / left edge down), so pitch = atan(a_x / (g + a_z)) gives
    zero tangential pseudo-gravity.
    """
    gz = 9.81 + a_z
    cp, sp, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    p_x = -a_x * cp + gz * sp
    p_y = -a_y * cr + gz * sr
    p_n = gz * cp * cr + a_x * sp + a_y * sr
    return p_x, p_y, p_n


class CupModel:
    def __init__(self, params: CupParams):
        self.params = params
        self.reset()

    def reset(self) -> None:
        self.phi = 0.0  # rocking angle, rad (>= 0)
        self.phi_dot = 0.0
        self.u = (1.0, 0.0)  # rocking direction in tray axes
        self.tipped = False
        self.slip_risk = False
        self.ratio = 0.0  # latest |p_t| / p_n, relative to the static tipping ratio r/h

    @property
    def tilt(self) -> np.ndarray:
        """Cup axis tilt relative to the tray normal, (x, y) components, rad (what cup IMU - tray IMU measures)."""
        return np.array([self.phi * self.u[0], self.phi * self.u[1]])

    def step(self, p_x: float, p_y: float, p_n: float, dt: float) -> None:
        if self.tipped:
            return
        p = self.params
        p_t = math.hypot(p_x, p_y)
        if p_n <= 0.1:  # (almost) airborne: count as maximal risk
            self.ratio = 10.0
            self.slip_risk = True
            return
        self.ratio = (p_t / p_n) / p.static_ratio
        if self.phi == 0.0 and self.phi_dot == 0.0:  # resting flat on the base
            if p_t / p_n > p.mu:
                self.slip_risk = True
            if self.ratio <= 1.0:
                return
            self.u = (p_x / p_t, p_y / p_t)  # start rocking toward the pseudo-gravity

        g_t = p_x * self.u[0] + p_y * self.u[1]
        c, s = math.cos(self.phi), math.sin(self.phi)
        torque = g_t * (p.com_height * c + p.radius * s) - p_n * (p.radius * c - p.com_height * s)
        self.phi_dot += torque / p.inertia_edge * dt
        self.phi += self.phi_dot * dt

        if self.phi <= 0.0:  # lands back on the base
            rebound = p.restitution * abs(self.phi_dot)
            self.phi = 0.0
            if rebound > 0.05:  # rock onto the opposite edge
                self.u = (-self.u[0], -self.u[1])
                self.phi_dot = rebound
            else:
                self.phi_dot = 0.0
        elif self.phi > p.critical_angle:
            self.tipped = True

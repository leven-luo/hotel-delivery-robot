"""Reference (non-learning) speed policies for the delivery env (simulator v1).

Group A = PresetSpeed with the env's tray_mode="feedforward" (experiment 1 also runs it with
tray_mode="fixed"). The tray itself is driven by the env's inner loop, so these policies only
output the speed action.
"""

from __future__ import annotations

import numpy as np

from sim.delivery import preset_speed
from sim.delivery_env import DeliveryEnv


class PresetSpeed:
    """Cruise at v_cruise, slow down for the turn, ignore doorways (the robot's map gives the turn)."""

    def __init__(self, env: DeliveryEnv, v_cruise: float = 1.0, a_lat: float = 1.5):
        assert env.n_act == 1, "preset speed is used with tray_mode 'fixed' or 'feedforward'"
        self.env, self.v_cruise, self.a_lat = env, v_cruise, a_lat
        self.name = f"A_preset_v{v_cruise:.1f}"

    def reset(self) -> None:
        pass

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        sim = self.env.sim
        v = preset_speed(sim.layout, sim.s, self.v_cruise, self.a_lat)
        return np.array([DeliveryEnv.speed_action(v)], dtype=np.float32)

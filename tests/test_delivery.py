"""Checks for simulator v1: cup model, closed-loop speed, pedestrian rules and the Gymnasium env."""

import importlib.util
import math
import unittest

import numpy as np

from sim.cup import CupModel, CupParams, tray_pseudo_gravity
from sim.delivery import A_EBRAKE, DeliveryParams, DeliverySim, Layout, PedestrianScenario, preset_speed

HAS_GYM = importlib.util.find_spec("gymnasium") is not None


def run_cup(a_x: float, seconds: float, pitch: float = 0.0, params: CupParams | None = None) -> CupModel:
    cup = CupModel(params or CupParams())
    for _ in range(int(seconds / 0.005)):
        cup.step(*tray_pseudo_gravity(a_x, 0.0, 0.0, pitch, 0.0), 0.005)
    return cup


class CupTest(unittest.TestCase):
    def test_stays_flat_below_static_threshold(self):
        p = CupParams()
        cup = run_cup(-0.9 * 9.81 * p.static_ratio, 1.0)
        self.assertEqual(cup.phi, 0.0)
        self.assertFalse(cup.tipped)

    def test_sustained_acceleration_above_threshold_tips(self):
        p = CupParams()
        self.assertTrue(run_cup(-1.3 * 9.81 * p.static_ratio, 1.0).tipped)

    def test_tilting_tray_into_acceleration_prevents_tip(self):
        p = CupParams()
        a = -1.3 * 9.81 * p.static_ratio
        cup = run_cup(a, 1.0, pitch=math.atan2(a, 9.81))
        self.assertFalse(cup.tipped)
        self.assertLess(cup.ratio, 1e-6)

    def test_short_pulse_rocks_and_recovers(self):
        p = CupParams()
        cup = CupModel(p)
        a = -1.5 * 9.81 * p.static_ratio
        for k in range(400):
            cup.step(*tray_pseudo_gravity(a if k < 8 else 0.0, 0.0, 0.0, 0.0, 0.0), 0.005)
        self.assertFalse(cup.tipped)
        self.assertEqual(cup.phi, 0.0)


class DeliverySimTest(unittest.TestCase):
    def run_preset(self, layout, ped, mode="feedforward", v_cruise=1.0):
        sim = DeliverySim(layout, ped, DeliveryParams(), tray_mode=mode)
        while not sim.done:
            sim.advance(preset_speed(layout, sim.s, v_cruise), None, 0.04)
        return sim

    def test_arrives_and_stops_at_goal(self):
        sim = self.run_preset(Layout(), PedestrianScenario(present=False))
        self.assertTrue(sim.arrived)
        self.assertLess(sim.v, 0.3)
        self.assertEqual(sim.ebrake_count, 0)

    def test_speed_follows_target_within_limits(self):
        sim = DeliverySim(Layout(l1=20.0), PedestrianScenario(present=False))
        speeds = []
        for _ in range(100):
            sim.advance(0.8, None, 0.04)
            speeds.append(sim.v)
        self.assertAlmostEqual(speeds[-1], 0.8, delta=0.02)
        self.assertLess(np.max(np.diff(speeds)) / 0.04, 1.6)  # A_ACC

    def test_blind_doorway_hides_pedestrian_until_in_corridor(self):
        ped = PedestrianScenario(present=True, trigger_dist=4.0, speed=1.0)
        for blind in (True, False):
            sim = DeliverySim(Layout(door_s=5.0, door_blind=blind), ped)
            sim.advance(0.0, None, 0.04)  # trigger: robot is 5 m away... not yet
            sim.s = 1.5  # place robot 3.5 m before the door; pedestrian starts walking
            sim.advance(0.0, None, 0.2)
            self.assertTrue(sim.ped.active)
            self.assertLess(sim.ped.y, -0.8)
            self.assertEqual(sim.ped_visible(), not blind)

    def test_emergency_brake_avoids_pedestrian_in_lane(self):
        # Pedestrian stands in the lane for a long time: the brake rule must stop the robot.
        ped = PedestrianScenario(present=True, trigger_dist=5.0, speed=1.2, pause_y=0.0, pause_time=30.0)
        sim = DeliverySim(Layout(door_s=6.0, door_blind=False), ped, time_limit=15.0)
        while not sim.done:
            sim.advance(1.0, None, 0.04)
        self.assertFalse(sim.collided)
        self.assertGreater(sim.ebrake_count, 0)
        self.assertTrue(sim.timeout)

    def test_fixed_tray_tips_on_emergency_brake_feedforward_does_not(self):
        ped = PedestrianScenario(present=True, trigger_dist=2.5, speed=1.2, pause_y=0.0, pause_time=3.0)
        layout = Layout(door_s=4.0, door_blind=True)
        self.assertGreater(A_EBRAKE / 9.81, CupParams().static_ratio)
        fixed = self.run_preset(layout, ped, "fixed", 1.2)
        ff = self.run_preset(layout, ped, "feedforward", 1.2)
        self.assertTrue(fixed.tipped)
        self.assertFalse(ff.tipped)


@unittest.skipUnless(HAS_GYM, "gymnasium not installed")
class DeliveryEnvTest(unittest.TestCase):
    def test_passes_gymnasium_checker(self):
        from gymnasium.utils.env_checker import check_env

        from sim.delivery_env import DeliveryConfig, DeliveryEnv

        for mode in ("feedforward", "residual"):
            check_env(DeliveryEnv(DeliveryConfig(tray_mode=mode)), skip_render_check=True)

    def test_action_sizes(self):
        from sim.delivery_env import DeliveryConfig, DeliveryEnv

        self.assertEqual(DeliveryEnv(DeliveryConfig(tray_mode="feedforward")).action_space.shape, (1,))
        self.assertEqual(DeliveryEnv(DeliveryConfig(tray_mode="residual")).action_space.shape, (3,))

    def test_preset_reference_delivers(self):
        from control.reference import PresetSpeed
        from sim.delivery_env import DeliveryConfig, DeliveryEnv

        env = DeliveryEnv(DeliveryConfig(tray_mode="feedforward", p_pedestrian=0.0))
        policy = PresetSpeed(env, 0.8)
        for seed in range(5):
            obs, _ = env.reset(seed=seed)
            while True:
                obs, _, term, trunc, info = env.step(policy(obs))
                if term or trunc:
                    break
            self.assertTrue(info["success"], info)


class RobustnessOptionsTest(unittest.TestCase):
    """Optional test conditions: traction limit, wet patch and the alternative brake rule."""

    def _run(self, params, ped=None, v=1.2, steps=100):
        from sim.delivery import DeliverySim, Layout, PedestrianScenario

        sim = DeliverySim(Layout(l1=8.0, door_s=5.0), ped or PedestrianScenario(present=False), params)
        acc = []
        for _ in range(steps):
            sim.advance(v, None, 0.04)
            acc.append((sim.s, abs(sim.a_x)))
            if sim.done:
                break
        return sim, acc

    def test_low_friction_limits_acceleration(self):
        from sim.delivery import DeliveryParams
        from sim.dynamics import G

        _, acc = self._run(DeliveryParams(floor_mu=0.1))
        self.assertLessEqual(max(a for _, a in acc), 0.1 * G + 1e-9)

    def test_wet_patch_only_acts_inside(self):
        from sim.delivery import DeliveryParams

        _, dry = self._run(DeliveryParams())
        _, wet = self._run(DeliveryParams(wet_patch=(50.0, 51.0, 0.1)))
        self.assertEqual(dry, wet)

    def test_no_brake_inside_zone_option(self):
        from sim.delivery import CLEAR_LONG, DeliveryParams, PedestrianScenario

        for flag in (True, False):
            sim, _ = self._run(DeliveryParams(brake_in_zone=flag), PedestrianScenario(present=True), steps=1)
            sim.s, sim.v = sim.layout.door_s - CLEAR_LONG + 0.05, 1.0  # front just inside the zone
            sim.ped.started, sim.ped.y = True, -0.6
            self.assertEqual(sim._ebrake_needed(), flag)


if __name__ == "__main__":
    unittest.main()

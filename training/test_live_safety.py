import math
import unittest

import numpy as np

import live_safety as ls


class Filter(unittest.TestCase):
    def make(self, **kw):
        f = ls.SafetyFilter(lo=[-1, -1], hi=[1, 1], kp=[100, 100], effort=[20, 20], dt=0.02, **kw)
        f.start([0.0, 0.0])
        return f

    def test_ramp_starts_from_the_standing_pose(self):
        f = self.make(ramp=2.0, max_speed=1e9, torque_fraction=1.0)
        out = f([0.5, 0.5], [0.0, 0.0])
        self.assertAlmostEqual(out[0], 0.5 * 0.02 / 2.0)

    def test_speed_limit_catches_a_glitch(self):
        f = self.make(ramp=0, max_speed=10.0, torque_fraction=1.0)
        self.assertAlmostEqual(f([0.9, 0.0], [0.0, 0.0])[0], 0.2)

    def test_torque_cap(self):
        f = self.make(ramp=0, max_speed=1e9, torque_fraction=0.5)
        out = f([0.9, -0.9], [0.0, 0.0])
        np.testing.assert_allclose(100 * np.abs(out), [10, 10])   # half of the 20 N m limit

    def test_joint_limits(self):
        f = self.make(ramp=0, max_speed=1e9, torque_fraction=1.0)
        self.assertEqual(f([5.0, 0.0], [0.95, 0.0])[0], 1.0)


class Stops(unittest.TestCase):
    def q(self, roll=0.0, pitch=0.0, yaw=0.0):
        cr, sr, cp, sp, cy, sy = (f(a / 2) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
        return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy]

    def test_upright_is_fine(self):
        self.assertIsNone(ls.problem(self.q(), 0.0, self.q(yaw=2.0)))

    def test_falling_away_from_the_target(self):
        self.assertIn("off the target", ls.problem(self.q(pitch=0.75), 0.0, self.q()))

    def test_leaning_with_the_target_is_not_falling(self):
        self.assertIsNone(ls.problem(self.q(pitch=0.4, yaw=1.0), 0.0, self.q(pitch=0.4, yaw=-0.5)))

    def test_bending_less_than_the_target_is_not_falling(self):
        self.assertIsNone(ls.problem(self.q(pitch=0.6), 0.0, self.q(pitch=1.3)))

    def test_leaning_sideways_under_a_forward_bend_is_falling(self):
        self.assertIn("off the target", ls.problem(self.q(roll=0.6), 0.0, self.q(pitch=1.3)))

    def test_suit_lost(self):
        self.assertIn("suit", ls.problem(self.q(), 0.3))


if __name__ == "__main__":
    unittest.main()

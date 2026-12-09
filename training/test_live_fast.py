"""Tests for the low-lag live path (live_predict.py, lindy_live_fast.py). Run in the sim environment:

    external/sim-venv/bin/python -m unittest training/test_live_fast.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_live import READY  # noqa: E402

if READY:
    import numpy as np
    import live_suit
    import live_predict
    import lindy_live_fast
    import rokoko_to_t1 as rt

SIM2MJ = list(range(23))[::-1]   # any order works; reversed checks the mapping
DT = 0.02


def qpos(joints):
    return np.concatenate([[0, 0, 0.7, 1, 0, 0, 0], joints])


@unittest.skipUnless(READY, "run inside external/sim-venv after `python training/setup_env.py sim`")
class LeadTargetTests(unittest.TestCase):
    def test_lead_zero_is_live_target(self):
        rng = np.random.default_rng(0)
        a, b = live_suit.LiveTarget(SIM2MJ, DT), live_predict.LeadTarget(SIM2MJ, DT, 0.0)
        for _ in range(10):
            q = qpos(rng.normal(size=23))
            for x, y in zip(a(q), b(q)):
                np.testing.assert_array_equal(x, y)

    def test_predicts_a_quadratic_exactly_on_the_arms_only(self):
        lead = 0.04
        t = live_predict.LeadTarget(SIM2MJ, DT, lead, window=4)
        path = lambda s: 0.3 + 2.0 * s - 5.0 * s * s   # noqa: E731
        for i in range(6):
            joints, speed, _ = t(qpos(np.full(23, path(i * DT))))
        now = 5 * DT
        names = [rt.JOINTS[m] for m in SIM2MJ]
        for k, n in enumerate(names):
            if "shoulder" in n or "elbow" in n:
                self.assertAlmostEqual(joints[k], path(now + lead), places=9)
                self.assertAlmostEqual(speed[k], 2.0 - 10.0 * (now + lead), places=6)
            else:
                self.assertAlmostEqual(joints[k], path(now), places=12)
        self.assertEqual(len(t.only), 8)

    def test_install_swaps_in_and_undo_restores(self):
        before = (live_suit.LiveRetargeter, live_suit.LiveTarget)
        undo = lindy_live_fast.install(0.04)
        try:
            self.assertIsNot(live_suit.LiveRetargeter, before[0])
            self.assertIsInstance(live_suit.LiveTarget(SIM2MJ, DT), live_predict.LeadTarget)
        finally:
            undo()
        self.assertEqual((live_suit.LiveRetargeter, live_suit.LiveTarget), before)


if __name__ == "__main__":
    unittest.main()

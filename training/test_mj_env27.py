"""Tests for mj_env27.py (Lindy with moving wrists). Needs `python training/setup_env.py sim` and the wrist STLs:

    external/sim-venv/bin/python -m unittest training/test_mj_env27.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "external" / "booster_deploy"), str(HERE)]
import numpy as np  # noqa: E402

import mj_env  # noqa: E402
import mj_env27  # noqa: E402
import mj_motion  # noqa: E402

DANCE_CSV = HERE.parent / "external" / "booster_assets" / "motions" / "T1" / "t1_dance.csv"


class Env27(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.motion = Path(cls.tmp.name) / "t1_dance.npz"
        mj_motion.convert(DANCE_CSV, cls.motion, 50)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_same_policy_shape_as_the_23_joint_env(self):
        env = mj_env27.TrackingEnv27(self.motion, train=True)
        obs, _ = env.reset(seed=0)
        self.assertEqual(obs.shape, (mj_env.OBS_SIZE,))
        self.assertEqual(env.action_space.shape, (23,))

    def test_wrists_follow_their_target_while_the_body_holds(self):
        env = mj_env27.TrackingEnv27(self.motion, train=False)
        env.reset_standing()
        target = np.array([0.5, -0.4, -0.5, 0.4])
        env.set_wrists(target)
        for _ in range(50):   # 1 s, zero action = Booster's standing pose
            env.act(np.zeros(23))
        np.testing.assert_allclose(env.data.qpos[env.qw], target, atol=0.08)
        self.assertGreater(env.data.qpos[2], 0.5)

    def test_wrist_targets_are_clipped_to_the_ranges(self):
        env = mj_env27.TrackingEnv27(self.motion, train=False)
        env.set_wrists([9, 9, -9, -9])
        np.testing.assert_allclose(env.wrist_cmd, [env.wrist_hi[0], env.wrist_hi[1], env.wrist_lo[2], env.wrist_lo[3]])

    def test_training_moves_the_wrist_targets_smoothly(self):
        env = mj_env27.TrackingEnv27(self.motion, train=True)
        env.reset(seed=1)
        env.wrist_moving = True
        cmds = []
        for _ in range(100):
            env.step(np.zeros(23))
            cmds.append(env.wrist_cmd.copy())
        cmds = np.array(cmds)
        self.assertGreater(np.ptp(cmds, axis=0).max(), 0.2)
        self.assertLess(np.abs(np.diff(cmds, axis=0)).max(), 0.3)


if __name__ == "__main__":
    unittest.main()

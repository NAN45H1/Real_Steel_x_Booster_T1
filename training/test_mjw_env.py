"""The GPU env (mjw_env.py) gives the same observations and rewards as the CPU env (mj_env.py).

Needs an NVIDIA GPU and `python training/setup_env.py warp`. Run with the warp venv:
    external/warp-venv/Scripts/python.exe -m unittest training/test_mjw_env.py   (Windows)
    external/warp-venv/bin/python -m unittest training/test_mjw_env.py
"""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "external" / "booster_deploy"), str(REPO / "training")]

import numpy as np  # noqa: E402

try:
    import torch
    import mjw_env
    HAVE_GPU = torch.cuda.is_available()
except ImportError:
    HAVE_GPU = False

import mj_env  # noqa: E402
import mj_motion  # noqa: E402

DANCE = REPO / "external" / "booster_assets" / "motions" / "T1" / "t1_dance.csv"


@unittest.skipUnless(HAVE_GPU, "needs CUDA PyTorch and MuJoCo Warp (setup_env.py warp)")
class GpuMatchesCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = REPO / "training" / "logs" / "test_mjw"
        cls.tmp.mkdir(parents=True, exist_ok=True)
        cls.motion = cls.tmp / "dance.npz"
        if not cls.motion.exists():
            mj_motion.convert(DANCE, cls.motion, 50)

    def test_same_steps(self):
        cpu = mj_env.TrackingEnv(self.motion, train=False)
        gpu = mjw_env.WarpTrackingEnv(self.motion, 2, train=False, graph=True)
        obs_c, _ = cpu.reset(seed=0)
        gpu.reset()
        obs_g = gpu.obs()[0].cpu().numpy()
        np.testing.assert_allclose(obs_g[0], obs_c, atol=1e-4)
        rng = np.random.default_rng(0)
        # random actions: the robot falls at step 48, so this also checks the termination
        for k in range(60):
            a = rng.normal(0, 0.3, 23).astype(np.float32)
            obs_c, r_c, fell_c, _, _ = cpu.step(a)
            obs_g, _, r_g, fell_g, _, _ = gpu.step(torch.tensor(np.stack([a, a]), device=gpu.dev))
            obs_g, r_g = obs_g.cpu().numpy(), r_g.cpu().numpy()
            np.testing.assert_allclose(obs_g[0], obs_g[1], atol=1e-5)
            np.testing.assert_allclose(obs_g[0], obs_c, atol=2e-3, err_msg="step %d" % k)
            self.assertAlmostEqual(float(r_g[0]), r_c, delta=1e-4, msg="step %d" % k)
            self.assertEqual(bool(fell_g[0]), fell_c, "step %d" % k)
            if fell_c:
                break
        self.assertTrue(fell_c, "random actions should topple the robot")

    def test_train_runs(self):
        gpu = mjw_env.WarpTrackingEnv(self.motion, 64, train=True)
        gpu.reset()
        for _ in range(30):
            obs, critic, r, fell, timed_out, terms = gpu.step(torch.zeros(64, 23, device=gpu.dev))
        self.assertTrue(torch.isfinite(obs).all() and torch.isfinite(r).all())
        self.assertEqual(obs.shape, (64, mj_env.OBS_SIZE))


if __name__ == "__main__":
    unittest.main()

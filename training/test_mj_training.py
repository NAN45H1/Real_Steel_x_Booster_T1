"""Tests for MuJoCo training (mj_motion, mj_env, lindy_mj_train). Run in the sim environment:

    external/sim-venv/bin/python -m unittest training/test_mj_training.py      (Windows: external\\sim-venv\\Scripts\\python.exe)

They need `python training/setup_env.py sim` and use Booster's own T1 dance and trained dance policy.
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEPLOY = REPO / "external" / "booster_deploy"
ASSETS = REPO / "external" / "booster_assets"
DANCE_CSV = ASSETS / "motions" / "T1" / "t1_dance.csv"
DANCE_NPZ = DEPLOY / "tasks" / "beyond_mimic" / "robots" / "t1" / "motions" / "t1_dance.npz"
DANCE_POLICY = DEPLOY / "tasks" / "beyond_mimic" / "robots" / "t1" / "models" / "t1_dance.pt"
sys.path[:0] = [str(DEPLOY), str(HERE)]

try:
    import numpy as np
    import torch
    import mj_env
    import mj_motion
    READY = True
except ImportError:
    READY = False


@unittest.skipUnless(READY, "run inside external/sim-venv after `python training/setup_env.py sim`")
class MotionTests(unittest.TestCase):
    def test_dance_matches_booster_trains_own_conversion(self):
        """Our MuJoCo FK of Booster's dance CSV equals the npz Booster made with Isaac Lab."""
        with tempfile.TemporaryDirectory() as d:
            mine = mj_motion.convert(DANCE_CSV, Path(d) / "dance.npz", 50)
        ref = np.load(DANCE_NPZ)
        self.assertEqual(list(mine["joint_names"]), list(ref["joint_names"]))
        self.assertEqual(list(mine["body_names"]), list(ref["body_names"]))
        for key, tol in (("joint_pos", 1e-4), ("joint_vel", 1e-2), ("body_pos_w", 3e-3), ("body_quat_w", 3e-3)):
            self.assertLess(np.abs(mine[key] - ref[key]).max(), tol, key)
        trunk = 0  # Booster's body velocities come from the physics; the trunk's are the same finite difference
        self.assertLess(np.abs(mine["body_lin_vel_w"][:, trunk] - ref["body_lin_vel_w"][:, trunk]).max(), 1e-3)

    def test_resample_keeps_duration(self):
        q = mj_motion.csv_to_qpos(mj_motion.read_csv(DANCE_CSV))[:301]  # 6 s at 50 fps
        self.assertEqual(len(mj_motion.resample(q, 50, 50)), 301)
        self.assertEqual(len(mj_motion.resample(q[::5], 10, 50)), 301)

    def test_wrong_columns_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.csv"
            p.write_text("0,0,0.7,0,0,0,1\n")
            with self.assertRaises(ValueError):
                mj_motion.read_csv(p)


@unittest.skipUnless(READY, "run inside external/sim-venv after `python training/setup_env.py sim`")
class EnvTests(unittest.TestCase):
    def run_policy(self, act):
        env = mj_env.TrackingEnv(DANCE_NPZ, train=False)
        obs, _ = env.reset(seed=0)
        errors = []
        while True:
            obs, _, fell, done, _ = env.step(act(obs))
            errors.append(np.abs(env.data.qpos[7:][env.sim2mj] - env.motion.joint_pos[env.t - 1]).mean())
            if fell or done:
                return env.t, fell, float(np.mean(errors)), env.motion.frames

    def test_booster_trained_policy_dances_in_our_env(self):
        """Same observation, action and PD as booster_deploy: Booster's Isaac-trained policy works unchanged."""
        policy = torch.jit.load(str(DANCE_POLICY))
        t, fell, err, frames = self.run_policy(lambda o: policy(torch.tensor(o)[None]).detach().numpy()[0])
        self.assertFalse(fell)
        self.assertEqual(t, frames - 1)
        self.assertLess(err, 0.1)

    def test_standing_still_falls_behind(self):
        t, fell, _, frames = self.run_policy(lambda o: np.zeros(23))
        self.assertTrue(fell)
        self.assertLess(t, 200)

    def test_training_env_randomises_and_runs(self):
        env = mj_env.TrackingEnv(DANCE_NPZ, train=True)
        starts = set()
        for s in range(20):
            env.reset(seed=s)
            starts.add(env.t)
        self.assertGreater(len(starts), 5)  # random start frames
        obs, reward, *_ = env.step(np.zeros(23, dtype=np.float32))
        self.assertEqual(obs.shape, (mj_env.OBS_SIZE,))
        self.assertTrue(np.isfinite(reward))

    def test_library_starts_in_every_motion(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("a", "b", "c"):
                Path(d, name + ".npz").write_bytes(DANCE_NPZ.read_bytes())
            env = mj_env.TrackingEnv(d, train=True)
            clips = set()
            for s in range(60):
                env.reset(seed=s)
                clips.add(env.clip)
        self.assertEqual(clips, {0, 1, 2})

    def test_evaluation_needs_one_motion(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("a", "b"):
                Path(d, name + ".npz").write_bytes(DANCE_NPZ.read_bytes())
            with self.assertRaises(ValueError):
                mj_env.TrackingEnv(d, train=False)


@unittest.skipUnless(READY, "run inside external/sim-venv after `python training/setup_env.py sim`")
class LiveFollowTests(unittest.TestCase):
    """The live path: frames one at a time, speeds from the previous frame only, start from standing."""

    def booster_policy(self):
        policy = torch.jit.load(str(DANCE_POLICY))
        return lambda o: policy(torch.as_tensor(o)[None]).detach().numpy()[0]

    def test_booster_policy_follows_the_dance_fed_live(self):
        import lindy_follow as lf
        r = lf.follow(self.booster_policy(), lf.motion_frames(DANCE_NPZ))
        self.assertTrue(r["passed"], r)
        self.assertGreater(r["seconds"], 32)

    def test_live_retargeting_equals_the_recorded_take_retargeting_and_is_fast(self):
        import time
        import lindy_follow as lf
        import rokoko_to_t1 as rt
        import test_rokoko_to_t1 as fake
        robot = rt.T1()
        rows = np.loadtxt(DANCE_CSV, delimiter=",")[:300]
        with tempfile.TemporaryDirectory() as d:
            take = Path(d) / "take.jsonl"
            fake.fake_take(take, rows, robot)
            t, pos = rt.load_take(take)
            offline, _ = rt.retarget(rt.resample(t, pos))
            start = time.monotonic()
            live = np.array(list(lf.take_frames(take)))
            per_frame = (time.monotonic() - start) / len(live)
        self.assertEqual(live.shape, offline.shape)
        self.assertLess(np.abs(live[:, 7:] - offline[:, 7:]).max(), 0.01)
        self.assertLess(per_frame, 0.02)  # keeps up with a 50 Hz stream


@unittest.skipUnless(READY, "run inside external/sim-venv after `python training/setup_env.py sim`")
class TrainExportTests(unittest.TestCase):
    def test_tiny_training_exports_a_policy_booster_deploy_can_load(self):
        import shutil
        import lindy_mj_train as tr
        name = "test_tiny_dance"
        motion = tr.MOTIONS / (name + ".npz")
        run = tr.RUNS / name
        dest = tr.POLICIES / name
        try:
            tr.MOTIONS.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(DANCE_NPZ, motion)
            py = sys.executable
            for cmd in (["train", name, "--envs", "1", "--steps", "1024"], ["export", name]):
                r = subprocess.run([py, str(HERE / "lindy_mj_train.py"), *cmd], capture_output=True, text=True,
                                   timeout=600)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            policy = torch.jit.load(str(dest / "policy.pt"))
            self.assertEqual(tuple(policy(torch.zeros(1, mj_env.OBS_SIZE)).shape), (1, 23))
            self.assertTrue((dest / "motion.npz").is_file())
        finally:
            for p in (run, dest):
                shutil.rmtree(p, ignore_errors=True)
            motion.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()

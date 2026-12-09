"""Tests for fall_guard.py and lindy_live_guarded.py. Run in the sim environment:

    external/sim-venv/bin/python -m unittest training/test_fall_guard.py

The end-to-end test streams a fake suit take into lindy_live_guarded's policy inside booster_deploy's MuJoCo
controller, as test_live.py does, shoves Lindy over and checks that it braces, then goes limp and stops.
"""
import math
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fall_guard as fg  # noqa: E402
import lindy_deploy  # noqa: E402

LO, HI = (np.array(b, float) for b in lindy_deploy.limit_bounds())
STAND = np.array([0, 0, 0.2, -1.3, 0, -0.5, 0.2, 1.3, 0, 0.5, 0, -0.2, 0, 0, 0.4, -0.2, 0, -0.2, 0, 0, 0.4, -0.2, 0])


def quat(roll=0.0, pitch=0.0, yaw=0.0):
    cr, sr, cp, sp, cy, sy = (f(a / 2) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy])


class FallGuardTests(unittest.TestCase):
    def test_direction_follows_the_tip_in_the_heading_frame(self):
        self.assertEqual(fg.fall_direction(quat(pitch=0.6)), "front")
        self.assertEqual(fg.fall_direction(quat(pitch=-0.6)), "back")
        self.assertEqual(fg.fall_direction(quat(roll=0.6)), "side")
        self.assertEqual(fg.fall_direction(quat(pitch=0.6, yaw=2.5)), "front")   # heading doesn't matter

    def test_brace_poses_are_inside_the_joint_limits(self):
        for p in fg.BRACE.values():
            q = fg.brace_pose(p, STAND, LO, HI)
            self.assertTrue(np.all(q >= LO) and np.all(q <= HI))

    def test_blends_from_where_it_was_then_hands_over_to_damping(self):
        g = fg.FallGuard(STAND, LO, HI, 0.02)
        g.start(STAND, quat(pitch=0.7))
        p = fg.BRACE["front"]
        goal = fg.brace_pose(p, STAND, LO, HI)
        first, gain = g()
        np.testing.assert_allclose(first, STAND + 0.02 / p["blend"] * (goal - STAND))
        self.assertEqual(gain, p["gain"])
        steps = 1
        while g() is not None:
            steps += 1
        self.assertAlmostEqual(steps * 0.02, p["hold"], delta=0.021)

    def test_needs_start_and_sane_gains(self):
        with self.assertRaises(RuntimeError):
            fg.FallGuard(STAND, LO, HI, 0.02)()
        bad = {k: dict(v, gain=5.0) for k, v in fg.BRACE.items()}
        with self.assertRaises(ValueError):
            fg.FallGuard(STAND, LO, HI, 0.02, brace=bad)


class FakePortal:
    """The bits of booster_deploy's BoosterRobotPortal that lindy_deploy's and our watchdog use."""

    def __init__(self, cfg):
        import logging
        self.exit_event = threading.Event()
        self.inference_process = object()
        self.logger = logging.getLogger("fake")
        self._rpy, self._stamp = (0.0, 0.0, 0.0), time.monotonic()


class WatchdogTests(unittest.TestCase):
    def setUp(self):
        import lindy_live_guarded as g
        self.g = g
        self.portal = g.guarded_portal_class(FakePortal)(None)
        self.portal._stamp = time.monotonic() + 60   # robot state stays fresh for the test

    def tearDown(self):
        self.portal.exit_event.set()

    def test_tilt_waits_for_the_brace(self):
        self.portal._rpy = (0.0, 0.8, 0.0)
        self.portal.bracing.set()
        time.sleep(0.3)
        self.assertIsNone(self.portal.stop_reason)

    def test_tilt_without_a_brace_is_damping(self):
        self.portal._rpy = (0.0, 0.8, 0.0)
        time.sleep(0.3)
        self.assertIn("brace did not start", self.portal.stop_reason)
        self.assertTrue(self.portal._safety_abort)

    def test_brace_end_is_damping(self):
        self.portal.bracing.set()
        self.portal.fell.set()
        time.sleep(0.05)
        self.assertEqual(self.portal.stop_reason, self.g.FELL)
        self.assertTrue(self.portal._safety_abort)


try:
    import torch  # noqa: F401
    import mujoco  # noqa: F401
    import test_live as tl
    READY = tl.READY and tl.DANCE_POLICY.exists()
except ImportError:
    READY = False


@unittest.skipUnless(READY, "run inside external/sim-venv after `python training/setup_env.py sim`")
class GuardedEndToEndTests(unittest.TestCase):
    def test_a_shove_over_braces_then_goes_limp(self):
        import lindy_live_guarded as g
        import rokoko_to_t1 as rt
        from booster_deploy.controllers.mujoco_controller import MujocoController

        rows = np.loadtxt(tl.DANCE_CSV, delimiter=",")[:int(8 * rt.FPS)]
        with tempfile.TemporaryDirectory() as d:
            take = Path(d) / "take.jsonl"
            stand = tl.fake.fake_take(take, rows, rt.T1())
            pos = tl.take_frames_raw(take)
        frames = [{b: v[i] for b, v in pos.items()} for i in range(len(pos["spine"]))]
        calibration = {b: [f[b] for f in frames[:stand]] for b in rt.BONES}
        dance = frames[stand:]
        cfg = g.make_task(tl.DANCE_POLICY, tl.PORT, None, calibration, None, 1.0)
        cfg.mujoco.visualize_reference_ghost = False
        stop = threading.Event()

        def send():
            out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            start = time.monotonic()
            for i, f in enumerate(dance):
                if stop.is_set():
                    break
                out.sendto(tl.packet(f), ("127.0.0.1", tl.PORT))
                time.sleep(max(0.0, start + (i + 1) / rt.FPS - time.monotonic()))
            out.close()

        c = MujocoController(cfg)
        c.update_state()
        threading.Thread(target=send, daemon=True).start()
        c.start()
        trunk = c.mj_model.body("trunk").id
        kp0 = c.robot.joint_stiffness.clone()
        phases, gains, step, start = [], [], 0, time.monotonic()
        try:
            while c.is_running and step < 300:
                c.mj_data.xfrc_applied[:] = 0
                if 50 <= step < 60:
                    c.mj_data.xfrc_applied[trunk, 0] = 600.0     # shove forward, 0.2 s
                c.update_state()
                c.ctrl_step(c.policy_step())
                phases.append(c.policy.phase)
                gains.append(float(c.robot.joint_stiffness[14] / kp0[14]))
                step += 1
                time.sleep(max(0.0, start + step * cfg.policy_dt - time.monotonic()))
        finally:
            stop.set()
            c.policy.suit.close()
        self.assertEqual(phases[0], "follow")
        self.assertIn("brace", phases)
        self.assertEqual(phases[-1], "limp")
        self.assertEqual(c.policy.guard.direction, "front")
        self.assertAlmostEqual(max(gains), fg.BRACE["front"]["gain"], places=3)
        self.assertEqual(gains[-1], 0.0)                         # limp: no stiffness
        self.assertFalse(c.is_running)                          # --sim closes after lying limp


if __name__ == "__main__":
    unittest.main()

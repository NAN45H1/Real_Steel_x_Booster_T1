"""Tests for live following (live_suit.py, lindy_follow.py, lindy_live.py). Run in the sim environment:

    external/sim-venv/bin/python -m unittest training/test_live.py      (Windows: external\\sim-venv\\Scripts\\python.exe)

The end-to-end test streams a fake Rokoko take of Booster's dance over UDP, in real time, into the exact
policy class lindy_live.py runs on Lindy, inside booster_deploy's MuJoCo controller, with Booster's trained
dance policy. It takes about 15 s.
"""
import json
import math
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEPLOY = REPO / "external" / "booster_deploy"
DANCE_CSV = REPO / "external" / "booster_assets" / "motions" / "T1" / "t1_dance.csv"
DANCE_NPZ = DEPLOY / "tasks" / "beyond_mimic" / "robots" / "t1" / "motions" / "t1_dance.npz"
DANCE_POLICY = DEPLOY / "tasks" / "beyond_mimic" / "robots" / "t1" / "models" / "t1_dance.pt"
sys.path[:0] = [str(DEPLOY), str(HERE)]

try:
    import numpy as np
    import torch
    import live_suit
    import lindy_follow as lf
    import rokoko_to_t1 as rt
    import test_rokoko_to_t1 as fake
    READY = True
except ImportError:
    READY = False

PORT = 14971


def booster_policy():
    policy = torch.jit.load(str(DANCE_POLICY))
    return lambda o: policy(torch.as_tensor(o)[None]).detach().numpy()[0]


def take_frames_raw(path):
    """Resampled 50 Hz bone positions of a recorded take: {bone: (N, 3)}."""
    t, pos = rt.load_take(path)
    return rt.resample(t, pos)


def packet(bones_row):
    body = {b: {"position": {"x": v[0], "y": v[1], "z": v[2]}} for b, v in bones_row.items()}
    return json.dumps({"scene": {"actors": [{"name": "fake", "body": body}]}}).encode()


@unittest.skipUnless(READY, "run inside external/sim-venv after `python training/setup_env.py sim`")
class LiveFollowTests(unittest.TestCase):
    def test_booster_policy_follows_the_dance_fed_live(self):
        r = lf.follow(booster_policy(), lf.motion_frames(DANCE_NPZ))
        self.assertTrue(r["passed"], r)
        self.assertGreater(r["seconds"], 32)

    def test_live_retargeting_equals_the_recorded_take_retargeting_and_is_fast(self):
        robot = rt.T1()
        rows = np.loadtxt(DANCE_CSV, delimiter=",")[:300]
        with tempfile.TemporaryDirectory() as d:
            take = Path(d) / "take.jsonl"
            fake.fake_take(take, rows, robot)
            offline, _ = rt.retarget(take_frames_raw(take))
            start = time.monotonic()
            live = np.array(list(lf.take_frames(take)))
            per_frame = (time.monotonic() - start) / len(live)
        self.assertEqual(live.shape, offline.shape)
        self.assertLess(np.abs(live[:, 7:] - offline[:, 7:]).max(), 0.01)
        self.assertLess(per_frame, 0.02)  # keeps up with a 50 Hz stream

    def test_follow_check_is_recorded_for_lindy_live(self):
        import lindy_live
        with tempfile.TemporaryDirectory() as d:
            Path(d, "policy.pt").write_bytes(DANCE_POLICY.read_bytes())
            with self.assertRaises(SystemExit):  # never checked
                lindy_live.approved_policy(d)
            lf.write_check(d, "x", {"passed": True})
            self.assertEqual(lindy_live.approved_policy(d), Path(d) / "policy.pt")
            Path(d, "policy.pt").write_bytes(b"changed")
            with self.assertRaises(SystemExit):
                lindy_live.approved_policy(d)
            lf.write_check(d, "x", {"passed": False})
            with self.assertRaises(SystemExit):
                lindy_live.approved_policy(d)


@unittest.skipUnless(READY, "run inside external/sim-venv after `python training/setup_env.py sim`")
class SuitStreamTests(unittest.TestCase):
    def test_poll_gives_the_newest_frame_and_reports_a_lost_stream(self):
        stream = live_suit.SuitStream(PORT)
        out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.assertIsNone(stream.poll())
            for x in (1.0, 2.0, 3.0):
                out.sendto(packet({b: (x, 0.0, 0.0) for b in rt.BONES}), ("127.0.0.1", PORT))
            time.sleep(0.05)
            self.assertEqual(stream.poll()["spine"][0], 3.0)
            time.sleep(live_suit.MAX_GAP + 0.05)
            with self.assertRaises(live_suit.StreamLost):
                stream.poll()
        finally:
            out.close()
            stream.close()


@unittest.skipUnless(READY, "run inside external/sim-venv after `python training/setup_env.py sim`")
class LindyLiveEndToEndTests(unittest.TestCase):
    def test_lindy_live_policy_follows_a_streamed_dance_in_booster_deploy(self):
        import lindy_live
        import lindy_sim2sim as sim
        from booster_deploy.controllers.mujoco_controller import MujocoController

        seconds = 10.0
        robot = rt.T1()
        rows = np.loadtxt(DANCE_CSV, delimiter=",")[:int(seconds * rt.FPS)]
        with tempfile.TemporaryDirectory() as d:
            take = Path(d) / "take.jsonl"
            stand = fake.fake_take(take, rows, robot)
            pos = take_frames_raw(take)
        frames = [{b: v[i] for b, v in pos.items()} for i in range(len(pos["spine"]))]
        calibration = {b: [f[b] for f in frames[:stand]] for b in rt.BONES}
        dance = frames[stand:]

        cfg = lindy_live.make_task(DANCE_POLICY, PORT, None, calibration, None)
        stop = threading.Event()

        def send():
            out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            start = time.monotonic()
            for i, f in enumerate(dance):
                if stop.is_set():
                    break
                out.sendto(packet(f), ("127.0.0.1", PORT))
                time.sleep(max(0.0, start + (i + 1) / rt.FPS - time.monotonic()))
            out.close()

        c = MujocoController(cfg)
        sender = threading.Thread(target=send, daemon=True)
        c.update_state()
        sender.start()
        c.start()  # LiveFollowPolicy.reset waits for the first suit frame
        low, worst_tilt, step, start = math.inf, 0.0, 0, time.monotonic()
        try:
            while c.is_running and step < len(dance) - 5:
                c.update_state()
                c.ctrl_step(c.policy_step())
                low = min(low, float(c.mj_data.qpos[2]))
                worst_tilt = max(worst_tilt, math.degrees(math.acos(min(1.0, sim.trunk_up(c.mj_data.qpos[3:7])))))
                step += 1
                time.sleep(max(0.0, start + step * cfg.policy_dt - time.monotonic()))  # real time, like the robot
        finally:
            stop.set()
            c.policy.suit.close()
        self.assertTrue(c.is_running, "stopped early: %s" % c.policy.stream_lost)
        self.assertGreater(low, 0.5)
        self.assertLess(worst_tilt, 30)
        err = float((c.robot.data.joint_pos[c.robot.data.real2sim_joint_indexes] - c.policy.cmd_dof_pos).abs().mean())
        self.assertLess(err, 0.25)


if __name__ == "__main__":
    unittest.main()

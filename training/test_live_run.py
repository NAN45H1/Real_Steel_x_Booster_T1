"""lindy_live_run.py: live follow on Lindy's current firmware with our own code. A fake Rokoko take of Booster's dance
is streamed over UDP in real time into lindy_live_run.main, driving the real-time MuJoCo fake robot of
test_sdk_deploy.py through the fake SDK, with Booster's trained dance policy. About 20 s.

    external/sim-venv/bin/python -m unittest training/test_live_run.py
"""
import io
import json
import math
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_live as tl  # noqa: E402
import test_sdk_deploy as fake  # noqa: E402

PORT = 14972


@unittest.skipUnless(tl.READY and tl.DANCE_POLICY.is_file(), "run inside external/sim-venv after setup_env.py sim")
class LiveRunTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import lindy_follow as lf
        robot = tl.rt.T1()
        rows = np.loadtxt(tl.DANCE_CSV, delimiter=",")[:int(12 * tl.rt.FPS)]
        with tempfile.TemporaryDirectory() as d:
            take = Path(d) / "take.jsonl"
            stand_frames = tl.fake.fake_take(take, rows, robot)
            pos = tl.take_frames_raw(take)
        frames = [{b: v[i] for b, v in pos.items()} for i in range(len(pos["spine"]))]
        self.stand, self.dance = frames[:stand_frames], frames[stand_frames:]
        self.folder = Path(tempfile.mkdtemp())
        (self.folder / "policy.pt").write_bytes(tl.DANCE_POLICY.read_bytes())
        lf.write_check(self.folder, "test", {"passed": True})

    def run_live(self, seconds, stream_for=None, hands=False):
        import lindy_sim2sim as sim
        import lindy_live_run as lr
        import lindy_follow_hands as lfh
        to = 14043 if hands else PORT   # with hands, the hands program takes the suit port and forwards
        following = threading.Event()
        stop = threading.Event()

        def send():
            out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            i, start = 0, None
            while not stop.is_set():
                if not following.is_set():
                    out.sendto(tl.packet(self.stand[i % len(self.stand)]), ("127.0.0.1", to))
                    i += 1
                    time.sleep(1.0 / tl.rt.FPS)
                    continue
                if start is None:
                    start, i = time.monotonic(), 0
                if i >= len(self.dance) or (stream_for is not None and time.monotonic() - start > stream_for):
                    break
                out.sendto(tl.packet(self.dance[i]), ("127.0.0.1", to))
                i += 1
                time.sleep(max(0.0, start + i / tl.rt.FPS - time.monotonic()))
            out.close()

        reset = lr.LivePolicy.reset

        def reset_and_go(policy, rpy):
            reset(policy, rpy)
            following.set()

        sdk = fake.FakeSdk(())
        sdk.world = fake.World(sim.load_task(ghost=False), None)
        self.last_sdk = sdk  # make_task would wrap the shared task cfg
        sender = threading.Thread(target=send, daemon=True)
        sender.start()
        out = io.StringIO()
        real = sys.stdout
        sys.stdout = fake.Tee(real, out)
        try:
            with mock.patch.object(lr, "COUNTDOWN", 0.0), mock.patch.object(lr.LivePolicy, "reset", reset_and_go):
                status = ["--status", str(self.folder / "status.json")]
                if hands:
                    code = lfh.main([str(self.folder), "--seconds", str(seconds), "--go", "--left", "fake-serial",
                                     "--right", "fake-modbus"] + status, sdk=sdk)
                else:
                    code = lr.main([str(self.folder), "--seconds", str(seconds), "--go", "--port", str(PORT)] + status,
                                   sdk=sdk, lines=io.StringIO(""))
        finally:
            sys.stdout = real
            stop.set()
            sdk.world.close()
        return code, sdk, sdk.world, out.getvalue()

    def test_speed_limit_catches_a_glitched_target(self):
        import torch
        import live_safety
        import lindy_live_run as lr
        import lindy_run as run
        calibration = {b: [f[b] for f in self.stand] for b in tl.rt.BONES}
        ours = lr.LivePolicy(tl.DANCE_POLICY, PORT + 2, None, calibration)
        ours.safe.start(run.Prepare.joint_pos)
        jump = torch.tensor(run.Prepare.joint_pos) + 2.0   # a 2 rad snap in one 20 ms step
        out = ours.safe(jump.numpy(), run.Prepare.joint_pos)
        moved = abs(out - torch.tensor(run.Prepare.joint_pos).numpy()).max()
        ours.close()
        self.assertLessEqual(moved, live_safety.MAX_SPEED * run.POLICY_DT + 1e-6)

    def test_targets_match_lindy_live_step_by_step(self):
        """The same suit frames and robot states give lindy_live.py's (booster_deploy's) joint targets."""
        import torch
        import lindy_live as live
        import lindy_live_run as lr
        import lindy_run as run
        import lindy_sdk_deploy as sdkdep
        calibration = {b: [f[b] for f in self.stand] for b in tl.rt.BONES}
        dance = self.dance

        class Suit:
            def __init__(self):
                self.i = 0

            def poll(self):
                self.i += 1
                return dance[self.i - 1]
            wait = poll

            def close(self):
                pass
        state = {}
        lindy = type("L", (), {"read": lambda s: (state["s"], 0.0), "set_target": lambda *a: None})()
        theirs = sdkdep.sdk_controller_class()(live.make_task(tl.DANCE_POLICY, PORT, None, calibration, None), lindy)
        theirs.policy.suit.close()
        theirs.policy.suit = Suit()
        ours = lr.LivePolicy(tl.DANCE_POLICY, PORT + 1, None, calibration)
        ours.suit.close()
        ours.suit = Suit()
        ours.safe.step = float("inf")  # main's lindy_live.py has no speed limit; the limits still apply to both
        g = torch.Generator().manual_seed(0)
        worst = 0.0
        for k in range(200):
            q = (torch.tensor(run.Prepare.joint_pos) + 0.1 * torch.randn(23, generator=g)).tolist()
            dq = (0.5 * torch.randn(23, generator=g)).tolist()
            rpy = (0.1 * torch.randn(3, generator=g)).tolist()
            gyro = (0.3 * torch.randn(3, generator=g)).tolist()
            state["s"] = (q, dq, [0.0] * 23, tuple(rpy), tuple(gyro))
            theirs.update_state()
            if k == 0:
                theirs.start()
                ours.reset(rpy)
            worst = max(worst, float((theirs.policy_step() - ours.step(q, dq, rpy, gyro)).abs().max()))
        self.assertLess(worst, 1e-4)

    def test_follows_a_streamed_dance_then_hands_back(self):
        # 6 s: at 7.8 s the dance leans 8 deg and the real-time robot overshoots to 35 deg (no delay in training;
        # see app/HANDOVER.md "Known risk"). lindy_live.py on booster_deploy would do the same.
        code, sdk, world, out = self.run_live(6)
        self.assertEqual(code, 0, out)
        self.assertEqual(sdk.modes, ["Custom", "Walking"])
        self.assertLess(world.max_tilt, math.radians(30))
        m = __import__("re").search(r"followed the motion to (\d\.\d+) rad", out)
        self.assertIsNotNone(m, out)
        self.assertLess(float(m.group(1)), 0.25)
        status = json.loads((self.folder / "status.json").read_text())   # what the app's page shows
        self.assertGreater(status["suit_fps"], 20)
        self.assertLess(status["suit_age_ms"], 100)
        self.assertIsNone(status["stream_lost"])
        print("live follow: %.3f rad, most tilted %.1f deg" % (float(m.group(1)), math.degrees(world.max_tilt)))

    def test_follows_with_hands_through_the_relay(self):
        code, sdk, world, out = self.run_live(4, hands=True)
        self.assertEqual(code, 0, out)
        self.assertEqual(sdk.modes, ["Custom", "Walking"])
        self.assertIn("Hands: opened and stopped.", out)
        self.assertGreater(json.loads((self.folder / "status.json").read_text())["suit_fps"], 20)  # via 14044

    def test_error_mid_run_still_hands_back(self):
        """Any error while Lindy follows (here: the app that started the run closed, so print() fails) must hand
        Lindy back, not leave it in Custom mode with no commands (lindy_rehearsal.py app_dies, 2026-12-10)."""
        import lindy_live_run as lr
        step = lr.LivePolicy.step

        def failing(policy, *a):
            if policy.frame == 100:
                raise OSError(5, "Input/output error")
            return step(policy, *a)
        with mock.patch.object(lr.LivePolicy, "step", failing):
            with self.assertRaises(OSError):
                self.run_live(6)
        self.assertEqual(self.last_sdk.modes, ["Custom", "Walking"])

    def test_suit_stream_lost_hands_back_to_walking(self):
        code, sdk, world, out = self.run_live(20, stream_for=2.0)
        self.assertIn("Suit stream lost", out)
        self.assertIn("no suit frame", json.loads((self.folder / "status.json").read_text())["stream_lost"])
        self.assertEqual(sdk.modes, ["Custom", "Walking"])
        self.assertLess(world.max_tilt, math.radians(30))


@unittest.skipUnless(tl.READY, "run inside external/sim-venv after setup_env.py sim")
class TolerantStreamTests(unittest.TestCase):
    """Stray or broken packets on the suit port are skipped, never decoded into the retargeter."""

    def test_skips_bad_packets_then_reports_lost(self):
        import lindy_live_run as lr
        port = PORT + 7
        suit = lr._suit_stream_class()(port, None)
        out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        bones = {b: (0.1, 0.2, 0.3) for b in tl.rt.BONES}
        try:
            out.sendto(tl.packet(bones), ("127.0.0.1", port))
            time.sleep(0.05)
            self.assertEqual(suit.poll(), bones)
            nan = dict(bones, spine=(float("nan"), 0.0, 0.0))
            for bad in (b"\x8b\x00not json", tl.packet(bones)[:40], tl.packet(nan),
                        json.dumps({"scene": {"actors": [{"name": "gloves", "body": {}}]}}).encode()):
                out.sendto(bad, ("127.0.0.1", port))
                time.sleep(0.02)
                self.assertIsNone(suit.poll())
            self.assertEqual(suit.skipped, 4)
            time.sleep(0.3)
            with self.assertRaises(tl.live_suit.StreamLost):
                suit.poll()
        finally:
            out.close()
            suit.close()

    def test_output_that_went_away_does_not_raise(self):
        import lindy_sdk_deploy as sdkdep

        class Gone:
            def write(self, t):
                raise OSError(5, "Input/output error")

            def flush(self):
                raise OSError(5, "Input/output error")
        safe = sdkdep.SafeOutput(Gone())
        print("Lindy is still followed", file=safe, flush=True)


if __name__ == "__main__":
    unittest.main()

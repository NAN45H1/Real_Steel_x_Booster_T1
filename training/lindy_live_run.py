"""Lindy follows your Rokoko suit live, on Lindy's current firmware, with our own code: Booster's motor SDK underneath,
nothing else of Booster's. The live-teleop counterpart of lindy_run.py (lindy_live.py needs firmware 1.7.2).

    python3 training/lindy_live_run.py training/policies/general --seconds 10        # asks yes, Enter, x, r
    python3 training/lindy_live_run.py training/policies/general --seconds 10 --go   # no prompts (the app)

Rokoko Studio's Custom stream (JSON, UDP 14043) must be sent to Lindy's address. The policy must have passed
`lindy_follow.py` unchanged (follow_check.json), as for lindy_live.py.

What happens:
  1. yes (or --go).
  2. Calibration: stand still and straight, feet flat, facing where Lindy faces. Enter, or with --go a 3 s countdown.
  3. x (or --go): Custom mode, Lindy goes to the prepare pose. r (or --go, after 1 s): Lindy follows you.
  4. --seconds reached, Ctrl-C, or the suit stream lost for 0.25 s: Lindy goes back to Walking.
Safety is lindy_sdk_deploy.py's Runner (tilt / lost robot state / wrong robot -> Damping at once) and
live_safety.py's filter on every target (joint limits and the 40 rad/s speed limit the policy was trained with). Lindy in the gantry, remote in hand, nobody within reach.
"""
import argparse
import signal
import sys
import time
from pathlib import Path

import numpy as np

import lindy_deploy as dep
import lindy_live as live
import lindy_run as run
import lindy_sdk_deploy as sdkdep

COUNTDOWN = 3.0  # s, with --go, before calibrating


class LivePolicy(run.MimicPolicy):
    """lindy_run's MimicPolicy with the target taken from the suit, live, instead of a motion file. The same
    observation, action scaling and joint limits; the command is lindy_live.py's (live_suit.py)."""

    def __init__(self, policy_file, port, actor, calibration, seconds=None):
        import torch
        import live_suit
        self.live_suit = live_suit
        self.model = run.load_model(policy_file)
        self.action_scale = torch.tensor(run.ACTION_FACTORS) * torch.tensor(run.EFFORT) / torch.tensor(run.STIFFNESS)
        self.default = torch.tensor(run.DEFAULT_POS, dtype=torch.float32)
        lo, hi = dep.limit_bounds()
        self.lo, self.hi = torch.tensor(lo), torch.tensor(hi)
        self.suit = live_suit.SuitStream(port, actor)
        self.retarget = live_suit.LiveRetargeter(calibration)
        # LiveTarget maps MuJoCo's joint order (= the real one) to the policy's
        self.target = live_suit.LiveTarget(run.REAL2SIM, run.POLICY_DT)
        self.end_frame = None if seconds is None else int(round(seconds / run.POLICY_DT))
        self.motion = type("Live", (), {"frames": 10 ** 9})()  # no end: lindy_sdk_deploy's Runner reads this
        self.stream_lost = None
        self.last_targets = None
        import live_safety
        self.safe = live_safety.SafetyFilter(lo, hi, run.STIFFNESS, run.EFFORT, run.POLICY_DT)

    @property
    def done(self):
        return self.stream_lost is not None or (self.end_frame is not None and self.frame >= self.end_frame)

    def _update(self, bones):
        import torch
        joints, speed, trunk = self.target(self.retarget(bones))
        self.cmd_pos = torch.tensor(np.asarray(joints), dtype=torch.float32)
        self.cmd_vel = torch.tensor(np.asarray(speed), dtype=torch.float32)
        self.cmd_quat = torch.tensor(np.asarray(trunk), dtype=torch.float32)

    def reset(self, rpy):
        import torch
        super().reset(rpy)
        prepare = torch.tensor(run.Prepare.joint_pos, dtype=torch.float32)
        self.last_targets = prepare  # where Lindy stands now: held if the suit is gone
        self.safe.start(prepare.numpy())
        try:
            self._update(self.suit.wait())
        except self.live_suit.StreamLost as e:
            self.stream_lost = str(e)
            self.cmd_pos = prepare[run.REAL2SIM]
            print("\nNo suit stream (%s): handing Lindy back." % e, flush=True)

    def observation(self, q, dq, rpy, gyro):
        import torch
        bones = self.suit.poll()  # raises StreamLost after 0.25 s without a frame
        if bones is not None:      # no new suit frame this step: keep the last target
            self._update(bones)
        cur = run.quat_mul(self.yaw0_inv, run.quat_from_rpy(*torch.tensor(rpy, dtype=torch.float32)))
        ori = run.quat_mul(run.quat_inv(cur), self.cmd_quat)
        q, dq = torch.tensor(q, dtype=torch.float32), torch.tensor(dq, dtype=torch.float32)
        return torch.cat([self.cmd_pos, self.cmd_vel, run.matrix_first_two_columns(ori),
                          torch.tensor(gyro, dtype=torch.float32), (q - self.default)[run.REAL2SIM],
                          dq[run.REAL2SIM], self.last_action]).reshape(1, -1)

    def step(self, q, dq, rpy, gyro):
        import torch
        if self.stream_lost is not None:
            self.frame += 1
            return self.last_targets
        try:
            targets = super().step(q, dq, rpy, gyro)
            self.last_targets = torch.tensor(self.safe(targets.numpy(), q), dtype=torch.float32)
        except self.live_suit.StreamLost as e:
            self.stream_lost = str(e)
            print("\nSuit stream lost (%s): handing Lindy back." % e, flush=True)
            self.frame += 1
        return self.last_targets

    def close(self):
        self.suit.close()


def calibrate(port, actor, lines, go):
    import live_suit
    print("Calibration: stand still and straight, feet flat, facing where Lindy faces.", flush=True)
    if go:
        for left in range(int(COUNTDOWN), 0, -1):
            print("  %d..." % left, flush=True)
            time.sleep(1.0)
    else:
        print("Press Enter when ready: ", end="", flush=True)
        lines.readline()
    stream = live_suit.SuitStream(port, actor)
    try:
        calibration = stream.calibrate()
    finally:
        stream.close()
    print("Calibrated (%d suit frames)." % len(next(iter(calibration.values()))), flush=True)
    return calibration


def _confirm(name, seconds, lines, go):
    print("Policy : %s" % name)
    print("Runs   : %s" % ("at most %.1f s" % seconds if seconds else "until Ctrl-C or Stop"))
    print("Lindy's whole body will follow you. Lindy must be in the gantry with its feet on the ground, standing")
    print("(Prepare mode), nobody within reach, the remote or the app's STOP at hand.")
    if go:
        print("--go: no prompts; calibration, Custom mode, the prepare pose, then Lindy follows you.", flush=True)
        return
    print("Type 'yes' to continue: ", end="", flush=True)
    if lines.readline().strip().lower() != "yes":
        raise SystemExit("cancelled")


def main(argv=None, sdk=None, lines=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", help="general policy folder that passed `lindy_follow.py`")
    ap.add_argument("--seconds", type=float, help="hand back after SECONDS (use it for the first runs)")
    ap.add_argument("--go", action="store_true", help="no prompts (yes, Enter, x, r): the app's safety box is the yes")
    ap.add_argument("--port", type=int, default=14043, help="Rokoko Studio Custom stream port")
    ap.add_argument("--actor", help="Rokoko actor name (default: the first with every bone)")
    ap.add_argument("--net", default="127.0.0.1", help="address for Booster's SDK (default 127.0.0.1, as the app)")
    args = ap.parse_args(argv)
    if args.seconds is not None and args.seconds <= 0:
        ap.error("--seconds must be positive")
    lines = lines or sys.stdin

    if sdk is None and Path(sys.prefix).resolve() != dep.ROBOT_VENV.resolve():
        py = dep.sim.venv_python(dep.ROBOT_VENV)
        if not py.exists():
            print("Set up first, on Lindy:  python3 training/setup_env.py robot")
            return 1
        import subprocess
        return subprocess.call([str(py), str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])])
    if sdk is None:
        try:
            import booster_robotics_sdk_python as sdk
        except ImportError:
            print("Booster's SDK is not in the robot environment. Run:  python3 training/setup_env.py robot")
            return 1

    import torch
    torch.set_num_threads(1)  # leave the other cores to the SDK's threads

    policy_file = live.approved_policy(args.policy)
    _confirm(policy_file, args.seconds, lines, args.go)
    calibration = calibrate(args.port, args.actor, lines, args.go)
    policy = LivePolicy(policy_file, args.port, args.actor, calibration, args.seconds)

    lindy = sdkdep.Lindy(sdk, args.net)
    try:
        t0 = time.monotonic()
        while lindy.read()[0] is None and time.monotonic() - t0 < sdkdep.FIRST_STATE_WAIT:
            time.sleep(0.05)
        state, _ = lindy.read()
        if state is None:
            print("No rt/low_state from Lindy in %.0f s: is this Lindy, and is Booster's software running?"
                  % sdkdep.FIRST_STATE_WAIT)
            return 1
        if len(state[0]) != len(run.JOINTS):
            print("Lindy reports %d joints; this is for the 23-joint T1" % len(state[0]))
            return 1
        controller = run.Controller(policy, lindy)
        policy.model(torch.zeros(1, 2 * 23 + 6 + 3 + 3 * 23))  # first call is slow: not in Custom mode
        runner = sdkdep.Runner(lindy, controller, lines, None, args.go)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        code = runner.run()
        if policy.stream_lost:
            print("stopped: suit stream lost (%s)" % policy.stream_lost, flush=True)
        return code
    finally:
        policy.close()
        lindy.close()


if __name__ == "__main__":
    sys.exit(main())

"""Lindy follows you live, in MuJoCo: Rokoko suit -> T1 pose (retargeted every frame) -> general policy -> physics.

    python training/lindy_follow.py suit training/policies/general             # live suit, MuJoCo window
    python training/lindy_follow.py take training/policies/general punch.jsonl  # a recorded take, played as if live
    python training/lindy_follow.py motion training/policies/general clip.npz  # a T1 motion, fed frame by frame

The policy only ever sees the current target frame, as it would live: target joint speeds are the
difference to the previous frame, and nothing looks ahead. `take` and `motion` print a pass/fail like
lindy_sim2sim.py; add --watch for a window. A policy trained on one motion only follows that motion;
a policy trained on a library (lindy_mj_train.py train <library>) is the one meant to follow you.

Live retargeting is rokoko_to_t1.py's, frame by frame: the first second of the stream is the
calibration (stand still and straight, feet flat), exactly as the first frame of a recorded take.
The real robot is not driven from here yet.
"""
import argparse
import math
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO / "training"
SIM_VENV = REPO / "external" / "sim-venv"
DEPLOY = REPO / "external" / "booster_deploy"

CALIBRATION_SECONDS = 1.0
MIN_TRUNK_HEIGHT = 0.40   # m, as lindy_sim2sim.py
MAX_JOINT_ERROR = 0.20    # rad, as lindy_sim2sim.py


def venv_python(venv):
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


class LiveRetargeter:
    """rokoko_to_t1's retargeting, one stream frame at a time. Built from the calibration frames (standing
    still and straight); each call turns one frame of bone positions into a T1 qpos (30,), w x y z root."""

    def __init__(self, calibration):
        import numpy as np
        import rokoko_to_t1 as rt
        self.np, self.rt = np, rt
        self.robot = rt.T1()
        self.first = {b: np.median(np.asarray(v, float), axis=0) for b, v in calibration.items()}
        pos = rt.to_robot_axes({b: np.asarray(v, float) for b, v in calibration.items()})
        self.scale = self.robot.leg_length / rt.human_leg_length(pos)
        q0 = self.robot.solve(rt.human_targets(self._axes(self.first), self.scale), 0, iterations=200)
        self.floor = self.robot.lowest_sole(q0)
        self.robot.d.qpos[:] = q0

    def _axes(self, bones):
        """Robot axes for [calibration frame, this frame]: to_robot_axes and human_targets take their
        reference (heading, origin, upright) from the first row, as in a recorded take."""
        np = self.np
        return self.rt.to_robot_axes({b: np.stack([self.first[b], np.asarray(bones[b], float)]) for b in self.first})

    def __call__(self, bones):
        q = self.robot.solve(self.rt.human_targets(self._axes(bones), self.scale), 1).copy()
        q[2] -= self.floor
        return q


class LiveTarget:
    """T1 qpos stream -> the policy's target: joint angles and speeds (Isaac Lab order) and trunk orientation
    relative to the first frame's heading. Speeds are backward differences: nothing looks ahead."""

    def __init__(self, env):
        self.env = env
        self.prev = None
        self.inv_yaw = None

    def __call__(self, qpos):
        import numpy as np
        import mj_env
        q = np.asarray(qpos[3:7], float)
        if self.inv_yaw is None:
            self.inv_yaw = mj_env.quat_conj(mj_env.yaw_quat(q))
        joints = np.asarray(qpos[7:], float)[self.env.sim2mj]
        speed = np.zeros(23) if self.prev is None else (joints - self.prev) / mj_env.POLICY_DT
        self.prev = joints
        return joints, speed, mj_env.quat_mul(self.inv_yaw, q)


def load_policy(folder):
    import torch
    path = Path(folder) / "policy.pt"
    if not path.is_file():
        raise SystemExit("no policy.pt in %s" % folder)
    policy = torch.jit.load(str(path), map_location="cpu").eval()

    def act(obs):
        with torch.inference_mode():
            return policy(torch.as_tensor(obs)[None]).numpy()[0]
    return act


def follow(policy, frames, watch=False):
    """Run the policy on a stream of T1 qpos (30,) at 50 Hz, from Booster's standing pose. Returns numbers."""
    import numpy as np
    import mj_env
    env = mj_env.TrackingEnv(train=False)
    env.reset_standing()
    target = LiveTarget(env)
    viewer = None
    if watch:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.model, env.data)
    errors, low, fell_at, n = [], math.inf, None, 0
    try:
        for qpos in frames:
            tick = time.monotonic()
            joints, speed, trunk = target(qpos)
            env.act(policy(env.observe(joints, speed, trunk)))
            errors.append(float(np.abs(env.data.qpos[7:][env.sim2mj] - joints).mean()))
            z = float(env.data.qpos[2])
            low = min(low, z)
            n += 1
            if z < MIN_TRUNK_HEIGHT:
                fell_at = n * mj_env.POLICY_DT
                break
            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.cam.lookat[:] = env.data.qpos[:3]
                viewer.sync()
                time.sleep(max(0.0, mj_env.POLICY_DT - (time.monotonic() - tick)))
    finally:
        if viewer is not None:
            viewer.close()
    err = float(np.mean(errors)) if errors else float("nan")
    return {"seconds": n * mj_env.POLICY_DT, "lowest_trunk": low, "mean_joint_error": err, "fell_at": fell_at,
            "passed": fell_at is None and err <= MAX_JOINT_ERROR}


def report(r):
    print("Ran    : %.1f s" % r["seconds"])
    print("Trunk  : lowest %.2f m" % r["lowest_trunk"])
    print("Joints : %.3f rad average distance from the target" % r["mean_joint_error"])
    if r["passed"]:
        print("Result : PASS, followed the whole stream and stayed up")
    elif r["fell_at"] is not None:
        print("Result : FAIL, fell at %.1f s" % r["fell_at"])
    else:
        print("Result : FAIL, stayed up but did not follow (joints off by more than %.2f rad)" % MAX_JOINT_ERROR)


def motion_frames(path):
    import numpy as np
    import mj_env
    m = mj_env.Motion(path)
    env = mj_env.TrackingEnv(train=False)
    for t in range(m.frames):
        yield np.concatenate([m.body_pos[t, env.anchor_motion], m.body_quat[t, env.anchor_motion],
                              m.joint_pos[t][env.mj2sim]])


def take_frames(path):
    import rokoko_to_t1 as rt
    t, pos = rt.load_take(path)
    pos = rt.resample(t, pos)
    calib = int(round(CALIBRATION_SECONDS * rt.FPS))
    live = LiveRetargeter({b: v[:calib] for b, v in pos.items()})
    for i in range(len(next(iter(pos.values())))):
        yield live({b: v[i] for b, v in pos.items()})


def suit_frames(port, actor=None):
    """Live Rokoko stream: calibrate on the first second, then the newest suit frame every 20 ms."""
    import rokoko_to_t1 as rt
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", port))
    sock.settimeout(rt.MAX_GAP)

    def newest():
        """Wait for a packet, then drain the socket: the newest suit frame."""
        try:
            packet, _ = sock.recvfrom(1 << 17)
        except socket.timeout:
            raise SystemExit("the Rokoko stream stopped (nothing for %.2f s)" % rt.MAX_GAP)
        sock.setblocking(False)
        try:
            while True:
                packet, _ = sock.recvfrom(1 << 17)
        except (BlockingIOError, ConnectionResetError):  # Windows reports stray ICMP errors on UDP sockets
            pass
        finally:
            sock.settimeout(rt.MAX_GAP)
        _, body = rt.find_actor(rt.decode(packet), actor)
        if body is None:
            raise SystemExit("the stream has no actor with all of: " + ", ".join(rt.BONES))
        return {b: tuple(body[b]["position"][k] for k in "xyz") for b in rt.BONES}

    print("Stand still and straight, feet flat: calibrating for %.0f s..." % CALIBRATION_SECONDS, flush=True)
    calib = []
    start = time.monotonic()
    while time.monotonic() - start < CALIBRATION_SECONDS:
        calib.append(newest())
        time.sleep(1.0 / rt.FPS)
    live = LiveRetargeter({b: [f[b] for f in calib] for b in rt.BONES})
    print("Go. Lindy follows you. Close the window to stop.", flush=True)
    try:
        while True:
            yield live(newest())
    finally:
        sock.close()


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suit", help="follow the live Rokoko stream in a MuJoCo window")
    s.add_argument("policy")
    s.add_argument("--port", type=int, default=14043)
    s.add_argument("--actor", help="Rokoko actor name (default: the first with every bone)")
    t = sub.add_parser("take", help="a recorded take (rokoko_to_t1.py record), played as if live")
    t.add_argument("policy")
    t.add_argument("take")
    t.add_argument("--watch", action="store_true")
    m = sub.add_parser("motion", help="a T1 motion .npz, fed frame by frame as if live")
    m.add_argument("policy")
    m.add_argument("motion")
    m.add_argument("--watch", action="store_true")
    args = ap.parse_args(raw)

    if Path(sys.prefix).resolve() != SIM_VENV.resolve():
        py = venv_python(SIM_VENV)
        if not (py.exists() and DEPLOY.exists()):
            print("Set up first:  python training/setup_env.py sim")
            return 1
        return subprocess.call([str(py), str(Path(__file__).resolve()), *raw])
    sys.path[:0] = [str(DEPLOY), str(TRAINING)]
    policy = load_policy(args.policy)
    if args.cmd == "suit":
        follow(policy, suit_frames(args.port, args.actor), watch=True)
        return 0
    frames = take_frames(args.take) if args.cmd == "take" else motion_frames(args.motion)
    r = follow(policy, frames, watch=args.watch)
    report(r)
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

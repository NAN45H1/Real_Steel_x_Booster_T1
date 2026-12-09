"""How late Lindy is behind your suit, measured in MuJoCo with recorded takes (nothing here touches the robot).

    python training/live_latency.py compute training/policies/general take.jsonl   # ms spent in each live step
    python training/live_latency.py motion  training/policies/general take.jsonl   # how far Lindy's joints trail
    python training/live_latency.py motion  training/policies/general take.jsonl --lead 0.04   # with prediction

`compute` replays the take over UDP on this machine as Rokoko Studio would (one packet per suit frame) and runs
lindy_live.py's step at 50 Hz: newest packet -> JSON -> retarget -> target -> policy -> safety filter. It times
each part and how old the suit frame is when its command goes out.

`motion` runs the policy in MuJoCo (lindy_follow.py's follow) and finds the delay between the pose your suit
asks for and the pose Lindy reaches: the shift (in 20 ms steps) that best lines up Lindy's joint movements with
the target's. This is the lag you see. --lead feeds the policy live_predict.LeadTarget's guess of where you will be
that many seconds ahead; lag and error are still measured against where you really were.
"""
import argparse
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO / "training"
SIM_VENV = REPO / "external" / "sim-venv"
DEPLOY = REPO / "external" / "booster_deploy"
MAX_SHIFT = 15        # policy steps (300 ms): the longest lag `motion` looks for


def packet(bones, sent):
    """A Rokoko Studio Custom-stream packet with one actor, plus the time it was sent (for the age)."""
    body = {b: {"position": {"x": v[0], "y": v[1], "z": v[2]}, "rotation": {"x": 0, "y": 0, "z": 0, "w": 1}}
            for b, v in bones.items()}
    return json.dumps({"sent": sent, "scene": {"actors": [{"name": "take", "body": body}]}}).encode()


def compute(policy, take, seconds, port):
    """Per-step timings (ms) of lindy_live.py's step on a take streamed over UDP at its own rate."""
    import numpy as np
    import mj_env
    import live_suit
    import live_safety
    import lindy_deploy
    import rokoko_to_t1 as rt
    t, pos = rt.load_take(take)
    pos = rt.resample(t, pos)
    n = min(len(next(iter(pos.values()))), int(seconds * rt.FPS))
    rows = [{b: tuple(v[i]) for b, v in pos.items()} for i in range(n)]
    calib = int(round(live_suit.CALIBRATION_SECONDS * rt.FPS))
    env = mj_env.TrackingEnv(train=False)
    env.reset_standing()
    lo, hi = lindy_deploy.limit_bounds()
    safe = live_safety.SafetyFilter(lo, hi, env.kp, env.effort, mj_env.POLICY_DT, kd=env.kd)
    safe.start(env.data.qpos[7:])
    stream = live_suit.SuitStream(port)
    retarget = live_suit.LiveRetargeter({b: [r[b] for r in rows[:calib]] for b in rt.BONES})
    target = live_suit.LiveTarget(env.sim2mj, mj_env.POLICY_DT)
    sent_at = {}

    def send():
        out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        start = time.perf_counter()
        for i, r in enumerate(rows):
            time.sleep(max(0.0, start + i / rt.FPS - time.perf_counter()))
            out.sendto(packet(r, time.perf_counter()), ("127.0.0.1", port))
        out.close()

    sender = threading.Thread(target=send, daemon=True)
    stream.last_time = time.monotonic()
    sender.start()
    parts = {k: [] for k in ("receive+json", "retarget", "target", "policy", "safety", "step total", "frame age")}
    next_tick = time.perf_counter()
    raw_newest = []
    _poll = stream.sock.recvfrom

    def recv(size):   # keep the sent stamp of the packet poll() ends up using
        p, a = _poll(size)
        raw_newest[:] = [p]
        return p, a
    stream.sock = _Wrap(stream.sock, recv)
    joints = speed = trunk = None
    while sender.is_alive() or joints is None:
        next_tick += mj_env.POLICY_DT
        time.sleep(max(0.0, next_tick - time.perf_counter()))
        a = time.perf_counter()
        bones = stream.poll()
        b = time.perf_counter()
        if bones is not None:
            sent = json.loads(raw_newest[0])["sent"]
            qpos = retarget(bones)
            c = time.perf_counter()
            joints, speed, trunk = target(qpos)
            d = time.perf_counter()
            parts["receive+json"].append(b - a)
            parts["retarget"].append(c - b)
            parts["target"].append(d - c)
        elif joints is None:
            continue
        else:
            d = time.perf_counter()
        action = policy(env.observe(joints, speed, trunk))
        e = time.perf_counter()
        raw = env.default_sim + np.asarray(action, float) * env.action_scale_sim
        safe(raw[env.mj2sim], env.data.qpos[7:], env.data.qvel[6:])
        f = time.perf_counter()
        env.act(action)   # physics: not part of the robot's step, not timed
        parts["policy"].append(e - d)
        parts["safety"].append(f - e)
        parts["step total"].append(f - a)
        parts["frame age"].append(f - sent)
    stream.close()
    return {k: 1000 * np.asarray(v) for k, v in parts.items()}


class _Wrap:
    """A socket whose recvfrom goes through `recv` (compute() uses it to read the sent stamp)."""

    def __init__(self, sock, recv):
        self._sock, self.recvfrom = sock, recv

    def __getattr__(self, name):
        return getattr(self._sock, name)


def lag(target, robot, dt):
    """(seconds, correlation): the shift that best lines up the robot's joint motion with the target's.
    target, robot: (N, joints) joint angles at dt. Uses joint speeds so standing offsets don't count; joints
    weighted by how much they move."""
    import numpy as np
    vt, vr = np.diff(target, axis=0), np.diff(robot, axis=0)

    def corr(s):   # robot at step i + s against target at step i (s < 0: the robot is ahead)
        a, b = (vt[:len(vt) - s], vr[s:]) if s >= 0 else (vt[-s:], vr[:len(vr) + s])
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    cs = {s: corr(s) for s in range(-MAX_SHIFT, MAX_SHIFT + 1)}
    s = max(cs, key=cs.get)
    c = cs[s]
    if -MAX_SHIFT < s < MAX_SHIFT:   # refine to under a step: parabola through the peak and its neighbours
        den = cs[s - 1] - 2 * c + cs[s + 1]
        s = s + (0.5 * (cs[s - 1] - cs[s + 1]) / den if den < 0 else 0.0)
    return s * dt, c


def motion(policy, take, lead, delay=0, window=4, arms_only=True):
    """Run the policy on a take as live, the target predicted `lead` s ahead (live_predict.py). Lag and error vs. the real target."""
    import numpy as np
    import mj_env
    import live_predict
    import lindy_follow as lf
    env = mj_env.TrackingEnv(train=False)
    env.reset_standing()
    env.delay = delay   # physics steps (5 ms each) before a motor target takes effect, as in training
    target = live_predict.LeadTarget(env.sim2mj, mj_env.POLICY_DT, lead, window, arms_only)
    want, got, fell = [], [], None
    for i, qpos in enumerate(lf.take_frames(take)):
        real = np.asarray(qpos[7:], float)[env.sim2mj]
        joints, speed, trunk = target(qpos)
        env.act(policy(env.observe(joints, speed, trunk)))
        want.append(real)
        got.append(env.data.qpos[7:][env.sim2mj].copy())
        if env.data.qpos[2] < lf.MIN_TRUNK_HEIGHT:
            fell = i * mj_env.POLICY_DT
            break
    want, got = np.asarray(want), np.asarray(got)
    arms = [i for i, n in enumerate(mj_env.T1.sim_joint_names) if "shoulder" in n or "elbow" in n]
    out = {"seconds": len(want) * mj_env.POLICY_DT, "fell_at": fell, "error": float(np.abs(want - got).mean())}
    out["lag"], out["corr"] = lag(want, got, mj_env.POLICY_DT)
    out["arm_lag"], _ = lag(want[:, arms], got[:, arms], mj_env.POLICY_DT)
    out["arm_error"] = float(np.abs(want[:, arms] - got[:, arms]).mean())
    return out


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compute", help="ms per live step, from UDP packet to motor targets")
    c.add_argument("policy")
    c.add_argument("take")
    c.add_argument("--seconds", type=float, default=20.0)
    c.add_argument("--port", type=int, default=14143, help="a free UDP port (not Studio's 14043)")
    c.add_argument("--fast", action="store_true", help="with lindy_live_fast.py's changes (1 thread, IK cap)")
    m = sub.add_parser("motion", help="how far Lindy's joints trail the target, in MuJoCo")
    m.add_argument("policy")
    m.add_argument("takes", nargs="+")
    m.add_argument("--lead", type=float, nargs="+", default=[0.0], help="prediction, seconds ahead (several: compare)")
    m.add_argument("--whole-body", action="store_true", help="predict every joint, not only shoulders and elbows")
    m.add_argument("--window", type=int, default=4, help="frames in LeadTarget's fit")
    m.add_argument("--delay", type=int, default=0, help="motor delay in 5 ms physics steps (training: 2-8)")
    args = ap.parse_args(raw)

    if Path(sys.prefix).resolve() != SIM_VENV.resolve():
        py = SIM_VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        if not (py.exists() and DEPLOY.exists()):
            print("Set up first:  python training/setup_env.py sim")
            return 1
        return subprocess.call([str(py), str(Path(__file__).resolve()), *raw])
    sys.path[:0] = [str(DEPLOY), str(TRAINING)]
    import numpy as np
    import lindy_follow as lf
    if args.cmd == "compute":
        if args.fast:
            import lindy_live_fast
            lindy_live_fast.install(0.0)
        parts = compute(lf.load_policy(args.policy), args.take, args.seconds, args.port)
        print("%-14s %8s %8s %8s" % ("ms", "median", "p95", "max"))
        for k, v in parts.items():
            print("%-14s %8.2f %8.2f %8.2f" % (k, np.median(v), np.percentile(v, 95), v.max()))
        return 0
    policy = lf.load_policy(args.policy)
    for lead in args.lead:
        for take in args.takes:
            r = motion(policy, take, lead, args.delay, args.window, not args.whole_body)
            print("lead %3.0f ms  %-28s lag %4.0f ms (arms %4.0f ms)  error %.3f rad (arms %.3f)%s" % (
                1000 * lead, Path(take).stem, 1000 * r["lag"], 1000 * r["arm_lag"], r["error"], r["arm_error"],
                "  FELL at %.1f s" % r["fell_at"] if r["fell_at"] is not None else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

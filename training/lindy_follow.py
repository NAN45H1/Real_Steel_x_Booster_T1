"""Check a general policy the way it will be used live, in MuJoCo on the laptop: frames one at a time.

    python training/lindy_follow.py motion training/policies/general clip.npz   # a T1 motion, fed frame by frame
    python training/lindy_follow.py take training/policies/general punch.jsonl   # a recorded suit take, as if live

The policy only ever sees the current target frame, as it does live (live_suit.py): target joint speeds
are the difference to the previous frame, nothing looks ahead, and Lindy starts from Booster's standing
pose. It prints a pass/fail like lindy_sim2sim.py; add --watch for a window. Use a motion or take the
policy never trained on. A pass is written to <policy>/follow_check.json, which lindy_live.py needs
before the policy may drive Lindy.

To follow your suit live: lindy_live.py --sim (MuJoCo) and then lindy_live.py on Lindy.
"""
import argparse
import datetime
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO / "training"
SIM_VENV = REPO / "external" / "sim-venv"
DEPLOY = REPO / "external" / "booster_deploy"

MIN_TRUNK_HEIGHT = 0.40   # m, as lindy_sim2sim.py
MAX_JOINT_ERROR = 0.20    # rad, as lindy_sim2sim.py
CHECK_FILE = "follow_check.json"


def venv_python(venv):
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
    import live_suit
    env = mj_env.TrackingEnv(train=False)
    env.reset_standing()
    target = live_suit.LiveTarget(env.sim2mj, mj_env.POLICY_DT)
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


def follow_safe(policy, frames, torque_fraction, fault=None, watch=False, **filter_kw):
    """follow() with live_safety's filter and stops, as lindy_live.py runs, and one fault injected on purpose:
    ("cutout", t): no suit frames from t s on; ("glitch", t): one suit frame with every arm joint 1 rad off;
    ("shove", t, newtons): a 0.2 s sideways shove on the trunk. Returns numbers incl. why and when it stopped."""
    import numpy as np
    import mujoco
    import mj_env
    import live_suit
    import live_safety
    import lindy_deploy
    env = mj_env.TrackingEnv(train=False)
    env.reset_standing()
    target = live_suit.LiveTarget(env.sim2mj, mj_env.POLICY_DT)
    lo, hi = lindy_deploy.limit_bounds()
    lo, hi = filter_kw.pop("limits", (lo, hi))
    safe = live_safety.SafetyFilter(lo, hi, env.kp, env.effort, mj_env.POLICY_DT, kd=env.kd,
                                    torque_fraction=torque_fraction, **filter_kw)
    safe.start(env.data.qpos[7:])
    trunk_id = env.model.body("Trunk").id if mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "Trunk") >= 0 else 1
    arms = [i for i, n in enumerate(env.model.joint(j).name for j in range(1, env.model.njnt))
            if "shoulder" in n.lower() or "elbow" in n.lower()]
    viewer = None
    if watch:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.model, env.data)
    errors, low, fell_at, stop, n, last_frame = [], math.inf, None, None, 0, 0.0
    max_torque, max_speed, prev_sent = 0.0, 0.0, None
    damping_from = None
    frames = iter(frames)
    joints = speed = trunk = None
    hard = fault is not None and fault[0] == "hard"
    if hard:   # ("hard", seed): what live use adds on top of a clean recording, all at once
        rng = np.random.default_rng(fault[1])
        import lindy_robot
        for b in lindy_robot.HAND_BODIES:           # the hands' real weight is still a guess
            env.model.body_mass[env.model.body(b).id] *= rng.uniform(*lindy_robot.HAND_MASS_SCALE)
        env.model.geom_friction[:, 0] *= rng.uniform(*HARD_FRICTION)
        lag = []                                     # suit -> robot latency on top of the policy's own
        next_shove, shove_until, shove = rng.uniform(*HARD_SHOVE_EVERY), -1.0, np.zeros(2)
    try:
        while True:
            tick = time.monotonic()
            now = n * mj_env.POLICY_DT
            qpos = None if (fault and fault[0] == "cutout" and now >= fault[1]) else next(frames, "end")
            if isinstance(qpos, str):
                break
            if hard and not isinstance(qpos, str):
                lag.append(qpos)
                qpos = lag.pop(0) if len(lag) > HARD_LAG_FRAMES else lag[0]   # the first frame until the lag fills
                if qpos is not None:
                    qpos = np.array(qpos, float)
                    qpos[7:] += rng.normal(0.0, HARD_JOINT_NOISE, 23)   # suit / retargeting jitter
            if qpos is not None:
                last_frame = now
                qpos = np.array(qpos, float)
                if fault and fault[0] == "glitch" and abs(now - fault[1]) < mj_env.POLICY_DT / 2:
                    qpos[7:][arms] += 1.0
                joints, speed, trunk = target(qpos)
            d = env.data
            env.data.xfrc_applied[:] = 0
            if fault and fault[0] == "shove" and fault[1] <= now < fault[1] + 0.2:
                d.xfrc_applied[trunk_id, 1] = fault[2]
            if hard:
                if now >= next_shove:
                    a = rng.uniform(0, 2 * math.pi)
                    shove = HARD_SHOVE_N * np.array([math.cos(a), math.sin(a)])
                    shove_until, next_shove = now + 0.2, now + rng.uniform(*HARD_SHOVE_EVERY)
                if now < shove_until:
                    d.xfrc_applied[trunk_id, :2] = shove
            if stop is None:
                stop = live_safety.problem(d.qpos[3:7], now - last_frame, trunk)
                if stop is not None:
                    damping_from = now
            if stop is None:
                action = policy(env.observe(joints, speed, trunk))
                raw = env.default_sim + np.asarray(action, float) * env.action_scale_sim
                sent = safe(raw[env.mj2sim], d.qpos[7:], d.qvel[6:])
                max_torque = max(max_torque, float(np.max(np.abs(env.kp * (sent - d.qpos[7:]) - env.kd * d.qvel[6:])
                                                          / env.effort)))
                if prev_sent is not None:
                    max_speed = max(max_speed, float(np.max(np.abs(sent - prev_sent))) / mj_env.POLICY_DT)
                prev_sent = sent
                env._pd_steps(sent)
                env.steps += 1
                env.prev_action, env.last_action = env.last_action, np.asarray(action, float)
                errors.append(float(np.abs(d.qpos[7:][env.sim2mj] - joints).mean()))
            else:   # Damping mode: motors only resist motion (on Lindy: the gantry holds it)
                for _ in range(mj_env.DECIMATION):
                    d.ctrl[:] = -env.kd * d.qvel[6:]
                    mujoco.mj_step(env.model, d)
            z = float(d.qpos[2])
            low = min(low, z)
            n += 1
            if z < MIN_TRUNK_HEIGHT and fell_at is None:
                fell_at = n * mj_env.POLICY_DT
            if stop is not None and n * mj_env.POLICY_DT > damping_from + 1.0:
                break
            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.cam.lookat[:] = d.qpos[:3]
                viewer.sync()
                time.sleep(max(0.0, mj_env.POLICY_DT - (time.monotonic() - tick)))
    finally:
        if viewer is not None:
            viewer.close()
    return {"seconds": n * mj_env.POLICY_DT, "lowest_trunk": low, "fell_at": fell_at, "stop": stop,
            "stopped_at": damping_from, "max_torque_fraction": max_torque, "max_target_speed": max_speed,
            "mean_joint_error": float(np.mean(errors)) if errors else float("nan")}


SAFETY_FAULTS = [("none", None), ("glitched suit frame", ("glitch", 8.0)), ("shove 40 N", ("shove", 8.0, 40.0)),
                 ("shove 150 N", ("shove", 8.0, 150.0)),
                 ("suit cuts out", ("cutout", 8.0)), ("shove 1500 N", ("shove", 8.0, 1500.0))]


def safety_check(policy, take, torque_fraction, watch=False, seconds=16.0):
    """Every SAFETY_FAULTS case on the first `seconds` of a take (faults at 8 s); prints what happened. True if
    every case behaved. Use a take where you stay under live_safety.TILT_LIMIT of lean for that long."""
    import itertools
    ok_all = True
    for name, fault in SAFETY_FAULTS:
        frames = itertools.islice(take_frames(take), int(seconds * 50))
        r = follow_safe(policy, frames, torque_fraction, fault, watch)
        if fault is None or fault[0] == "glitch" or (fault[0] == "shove" and fault[2] < 100):
            ok = r["stop"] is None and r["fell_at"] is None      # must ride it out
        elif fault[0] == "cutout":
            ok = r["stop"] is not None and r["stopped_at"] - fault[1] <= 0.30
        else:
            ok = r["fell_at"] is None or (r["stop"] is not None and r["fell_at"] > r["stopped_at"])  # ride it out, or stop first
        ok_all &= ok
        print("%-20s %s  ran %.1f s, stop: %s%s, peak torque %.0f%% of limit, fastest target %.1f rad/s, %.3f rad off"
              % (name, "OK  " if ok else "BAD ", r["seconds"], r["stop"] or "none",
                 " at %.2f s" % r["stopped_at"] if r["stop"] else "", 100 * r["max_torque_fraction"],
                 r["max_target_speed"], r["mean_joint_error"]))
    return ok_all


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


def write_check(folder, source, result):
    """Record the verdict next to the policy; lindy_live.py drives Lindy only with a passed, unchanged policy."""
    record = {"passed": result["passed"], "policy_sha256": sha256(Path(folder) / "policy.pt"),
              "followed": str(source), "checked": datetime.datetime.now().isoformat(timespec="seconds"),
              "result": result}
    (Path(folder) / CHECK_FILE).write_text(json.dumps(record, indent=2) + "\n")


def motion_frames(path):
    import numpy as np
    import mj_env
    m = mj_env.Motion(path)
    env = mj_env.TrackingEnv(train=False)
    for t in range(m.frames):
        yield np.concatenate([m.body_pos[t, env.anchor_motion], m.body_quat[t, env.anchor_motion],
                              m.joint_pos[t][env.mj2sim]])


def take_frames(path):
    import live_suit
    import rokoko_to_t1 as rt
    t, pos = rt.load_take(path)
    pos = rt.resample(t, pos)
    calib = int(round(live_suit.CALIBRATION_SECONDS * rt.FPS))
    live = live_suit.LiveRetargeter({b: v[:calib] for b, v in pos.items()})
    for i in range(len(next(iter(pos.values())))):
        yield live({b: v[i] for b, v in pos.items()})


def _quat_mul(a, b):
    import numpy as np
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


HARD_LAG_FRAMES = 3          # 60 ms more suit latency
HARD_JOINT_NOISE = 0.015     # rad of jitter on every target joint, every frame
HARD_SHOVE_N = 60.0          # a 0.2 s shove in a random direction ...
HARD_SHOVE_EVERY = (4.0, 8.0)  # ... every this many seconds
HARD_FRICTION = (1.0, 1.0)   # floor friction scale (exam 2: slipperier)
LOWEST_FOLLOWABLE = 0.45   # m of target trunk height; lower is kneeling, crawling or lying down


def stitched_frames(takes, blend=1.0, fps=50, cut=None):
    """Several takes as one continuous stream, the way one person moves from one thing to the next: each take
    is turned and moved to carry on where the last one ended (heading and floor position), then blended in over
    `blend` s. Every take keeps its own calibration (they are different people)."""
    import numpy as np
    out, last = [], None
    for take in takes:
        frames = [np.array(f, float) for f in (cut or list)(frames_of(take))]
        if last is not None:
            dyaw = _yaw(last[3:7]) - _yaw(frames[0][3:7])
            c, s_ = math.cos(dyaw), math.sin(dyaw)
            rot = np.array([math.cos(dyaw / 2), 0.0, 0.0, math.sin(dyaw / 2)])
            o = frames[0][:2].copy()
            for f in frames:
                x, y = f[0] - o[0], f[1] - o[1]
                f[0], f[1] = last[0] + c * x - s_ * y, last[1] + s_ * x + c * y
                f[3:7] = _quat_mul(rot, f[3:7])
            n = int(blend * fps)
            for k in range(1, n + 1):
                a = k / (n + 1)
                f = (1 - a) * last + a * frames[0]
                if np.dot(last[3:7], frames[0][3:7]) < 0:
                    f[3:7] = (1 - a) * last[3:7] - a * frames[0][3:7]
                f[3:7] /= np.linalg.norm(f[3:7])
                out.append(f)
        out.extend(frames)
        last = frames[-1]
    return out


def frames_of(src):
    """T1 target frames from a suit take (.jsonl, through the live retargeter) or a T1 motion (.npz)."""
    return take_frames(src) if str(src).endswith(".jsonl") else motion_frames(src)


EXAM2 = {"HARD_LAG_FRAMES": 5, "HARD_JOINT_NOISE": 0.02, "HARD_SHOVE_N": 90.0, "HARD_SHOVE_EVERY": (3.0, 6.0),
         "HARD_FRICTION": (0.5, 1.0)}
# Exam levels, harder each time (Mike, 2026-12-05: "when the score is high enough change the test and add harder
# things"). eval_general.ps1 moves up a level once a policy passes the current one twice in a row.
EXAM_LEVELS = {
    2: EXAM2,
    3: {"HARD_LAG_FRAMES": 7, "HARD_JOINT_NOISE": 0.03, "HARD_SHOVE_N": 120.0, "HARD_SHOVE_EVERY": (2.5, 5.0),
        "HARD_FRICTION": (0.4, 1.0)},
    4: {"HARD_LAG_FRAMES": 10, "HARD_JOINT_NOISE": 0.04, "HARD_SHOVE_N": 150.0, "HARD_SHOVE_EVERY": (2.0, 4.0),
        "HARD_FRICTION": (0.35, 1.0)},
    5: {"HARD_LAG_FRAMES": 12, "HARD_JOINT_NOISE": 0.05, "HARD_SHOVE_N": 180.0, "HARD_SHOVE_EVERY": (1.5, 3.5),
        "HARD_FRICTION": (0.3, 1.0)},
}


def exam2(policy, motions, level=2):
    """Exam 2, nothing the policy trained against: motions it never trained on (the held-out pieces), each on
    its own and all chained into one stream, through live_safety, with stronger trouble than --hard: 100 ms
    more lag, 0.02 rad jitter, 90 N shoves every 3-6 s, floor friction down to half, hand weight +-20%.
    Scores balance: a run passes if Lindy never falls (or trips the fall stop)."""
    trouble = EXAM_LEVELS[level]
    saved = {k: globals()[k] for k in trouble}
    globals().update(trouble)
    try:
        def doable(frames):
            out = []
            for f in frames:
                if f[2] < LOWEST_FOLLOWABLE:
                    break
                out.append(f)
            return out
        runs = [(Path(m).stem, lambda m=m: doable(frames_of(m))) for m in motions]
        runs.append(("all %d chained" % len(motions), lambda: stitched_frames(motions, cut=doable)))
        passed, lines = 0, []
        for i, (name, frames) in enumerate(runs):
            frames = list(frames())
            r = follow_safe(policy, frames, 1.0, ("hard", 1000 + i))
            ok = r["stop"] is None and r["fell_at"] is None
            passed += ok
            lines.append("%-30s %s %5.1f of %5.1f s%s, %.3f rad off" % (
                name, "PASS" if ok else "FAIL", r["seconds"], len(frames) / 50.0,
                "" if ok else " (%s)" % (r["stop"] or "fell"), r["mean_joint_error"]))
        return passed, len(runs), lines
    finally:
        globals().update(saved)


def live_check(policy, takes, torque_fraction=None, hard=False):
    """The live-teleop exam: every take on its own, then all of them chained into one stream, all through
    live_safety's filter (torque capped) and stops, as lindy_live.py runs. Returns (passed, total, lines)."""
    import live_safety
    tf = live_safety.TORQUE_FRACTION if torque_fraction is None else torque_fraction
    def doable(frames):   # up to where the person goes to the floor: no T1 policy should follow that
        out = []
        for f in frames:
            if f[2] < LOWEST_FOLLOWABLE:
                break
            out.append(f)
        return out

    runs = [(Path(t).stem, lambda t=t: doable(take_frames(t))) for t in takes]
    runs.append(("all %d chained" % len(takes), lambda: stitched_frames(takes, cut=doable)))
    passed, lines = 0, []
    for name, frames in runs:
        frames = list(frames())
        r = follow_safe(policy, frames, tf, ("hard", len(lines)) if hard else None)
        ok = r["stop"] is None and r["fell_at"] is None
        passed += ok
        lines.append("%-26s %s %5.1f of %5.1f s%s, %.3f rad off" % (
            name, "PASS" if ok else "FAIL", r["seconds"], len(frames) / 50.0,
            "" if ok else " (%s)" % (r["stop"] or "fell"), r["mean_joint_error"]))
    return passed, len(runs), lines


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("motion", help="a T1 motion .npz, fed frame by frame as if live")
    m.add_argument("policy")
    m.add_argument("motion")
    m.add_argument("--watch", action="store_true")
    t = sub.add_parser("take", help="a recorded take (rokoko_to_t1.py record), played as if live")
    t.add_argument("policy")
    t.add_argument("take")
    t.add_argument("--watch", action="store_true")
    sf = sub.add_parser("safety", help="live_safety.py's filter and stops, with faults injected, on a take")
    sf.add_argument("policy")
    sf.add_argument("take")
    sf.add_argument("--torque", type=float, default=1.0, help="torque fraction (1.0 = no cap, as live_safety.TORQUE_FRACTION)")
    sf.add_argument("--watch", action="store_true")
    lv = sub.add_parser("live", help="the live-teleop exam: suit takes alone and chained, with live_safety")
    lv.add_argument("policy")
    lv.add_argument("takes", nargs="+")
    lv.add_argument("--torque", type=float, default=None)
    lv.add_argument("--hard", action="store_true", help="add suit lag and jitter, random shoves, hand weight +-20%%")
    e2 = sub.add_parser("exam2", help="unseen motions alone and chained, with stronger trouble than live --hard")
    e2.add_argument("policy")
    e2.add_argument("motions", nargs="+", help="T1 motions (.npz) or takes it never trained on")
    e2.add_argument("--level", type=int, default=2, choices=sorted(EXAM_LEVELS),
                    help="2 = exam 2; each level up: more lag and jitter, harder and more frequent shoves, slipperier")
    args = ap.parse_args(raw)

    if Path(sys.prefix).resolve() != SIM_VENV.resolve():
        py = venv_python(SIM_VENV)
        if not (py.exists() and DEPLOY.exists()):
            print("Set up first:  python training/setup_env.py sim")
            return 1
        return subprocess.call([str(py), str(Path(__file__).resolve()), *raw])
    sys.path[:0] = [str(DEPLOY), str(TRAINING)]
    if args.cmd == "exam2":
        passed, total, lines = exam2(load_policy(args.policy), args.motions, args.level)
        print("\n".join(lines))
        print("Exam level %d: %d of %d PASS" % (args.level, passed, total))
        return 0 if passed == total else 1
    if args.cmd == "live":
        passed, total, lines = live_check(load_policy(args.policy), args.takes, args.torque, args.hard)
        print("\n".join(lines))
        print("%s exam: %d of %d PASS" % ("Hard live" if args.hard else "Live", passed, total))
        return 0 if passed == total else 1
    if args.cmd == "safety":
        return 0 if safety_check(load_policy(args.policy), args.take, args.torque, args.watch) else 1
    source = args.take if args.cmd == "take" else args.motion
    frames = take_frames(source) if args.cmd == "take" else motion_frames(source)
    r = follow(load_policy(args.policy), frames, watch=args.watch)
    report(r)
    write_check(args.policy, source, r)
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Check live_safety.py's filter and stops in MuJoCo by breaking things on purpose (gantry checklist, step A):

    python training/lindy_safety_check.py training/policies/general training/motions/takes/dance2_subject4.jsonl

The policy follows the first 16 s of a recorded suit take (as lindy_follow.py take), through live_safety's
SafetyFilter and problem() stops, as Lindy runs live. Each case injects one fault at 8 s:
  none, glitched suit frame, shove 40 N, suit cuts out     -> must ride it out, or (cut-out) stop within 0.3 s;
  shove 150 N, shove 1500 N                                  -> ride it out, or stop before falling.
After a stop Lindy is in Damping (motors only resist motion) for 1 s, as on the robot. Prints one line per case;
exit 0 if every case behaved. Use a take where you stay under live_safety.TILT_LIMIT of lean for 16 s.
"""
import argparse
import itertools
import math
import sys
from pathlib import Path

import lindy_follow as lf

FAULT_AT = 8.0      # s into the take
SECONDS = 16.0      # s of the take per case
CUTOUT_STOP = 0.30  # s: the suit cut-out must stop Lindy within this (live_safety.STREAM_TIMEOUT + a step)
CASES = [("none", None), ("glitched suit frame", ("glitch", FAULT_AT)), ("shove 40 N", ("shove", FAULT_AT, 40.0)),
         ("shove 150 N", ("shove", FAULT_AT, 150.0)), ("suit cuts out", ("cutout", FAULT_AT)),
         ("shove 1500 N", ("shove", FAULT_AT, 1500.0))]


def follow_safe(policy, frames, fault):
    """lindy_follow.follow() with live_safety in the loop and one fault injected:
    ("cutout", t): no suit frames from t on; ("glitch", t): one frame with every arm joint 1 rad off;
    ("shove", t, newtons): a 0.2 s sideways shove on the trunk."""
    import numpy as np
    import mujoco
    import mj_env
    import live_suit
    import live_safety
    import lindy_deploy
    env = mj_env.TrackingEnv(train=False)
    env.reset_standing()
    d = env.data
    target = live_suit.LiveTarget(env.sim2mj, mj_env.POLICY_DT)
    lo, hi = lindy_deploy.limit_bounds()
    safe = live_safety.SafetyFilter(lo, hi, env.kp, env.effort, mj_env.POLICY_DT, kd=env.kd)
    safe.start(d.qpos[7:])
    trunk_id = env.model.body("trunk").id
    names = [env.model.joint(j).name.lower() for j in range(1, env.model.njnt)]
    arms = [i for i, n in enumerate(names) if "shoulder" in n or "elbow" in n]
    errors, low, fell_at, stop, stopped_at, n, last_frame = [], math.inf, None, None, None, 0, 0.0
    frames = iter(frames)
    joints = speed = trunk = None
    while True:
        now = n * mj_env.POLICY_DT
        qpos = None if (fault and fault[0] == "cutout" and now >= fault[1]) else next(frames, "end")
        if isinstance(qpos, str):
            break
        if qpos is not None:
            last_frame = now
            qpos = np.array(qpos, float)
            if fault and fault[0] == "glitch" and abs(now - fault[1]) < mj_env.POLICY_DT / 2:
                qpos[7:][arms] += 1.0
            joints, speed, trunk = target(qpos)
        d.xfrc_applied[:] = 0
        if fault and fault[0] == "shove" and fault[1] <= now < fault[1] + 0.2:
            d.xfrc_applied[trunk_id, 1] = fault[2]
        if stop is None:
            stop = live_safety.problem(d.qpos[3:7], now - last_frame, trunk)
            stopped_at = now if stop is not None else None
        if stop is None:
            action = np.asarray(policy(env.observe(joints, speed, trunk)), float)
            raw = env.default_sim + action * env.action_scale_sim
            env._pd_steps(safe(raw[env.mj2sim], d.qpos[7:], d.qvel[6:]))
            env.steps += 1
            env.prev_action, env.last_action = env.last_action, action
            errors.append(float(np.abs(d.qpos[7:][env.sim2mj] - joints).mean()))
        else:  # Damping mode: motors only resist motion (on Lindy the gantry holds it)
            for _ in range(mj_env.DECIMATION):
                d.ctrl[:] = -env.kd * d.qvel[6:]
                mujoco.mj_step(env.model, d)
        low = min(low, float(d.qpos[2]))
        n += 1
        if d.qpos[2] < lf.MIN_TRUNK_HEIGHT and fell_at is None:
            fell_at = n * mj_env.POLICY_DT
        if stop is not None and n * mj_env.POLICY_DT > stopped_at + 1.0:
            break
    return {"seconds": n * mj_env.POLICY_DT, "lowest_trunk": low, "fell_at": fell_at, "stop": stop,
            "stopped_at": stopped_at, "mean_joint_error": float(np.mean(errors)) if errors else float("nan")}


def behaved(fault, r):
    if fault is None or fault[0] == "glitch" or (fault[0] == "shove" and fault[2] < 100):
        return r["stop"] is None and r["fell_at"] is None
    if fault[0] == "cutout":
        return r["stop"] is not None and r["stopped_at"] - fault[1] <= CUTOUT_STOP
    return r["fell_at"] is None or (r["stop"] is not None and r["fell_at"] > r["stopped_at"])


def check(policy, take):
    ok_all = True
    for name, fault in CASES:
        r = follow_safe(policy, itertools.islice(lf.take_frames(take), int(SECONDS * 50)), fault)
        ok = behaved(fault, r)
        ok_all &= ok
        print("%-20s %s ran %.1f s, stop: %s%s, lowest trunk %.2f m, %.3f rad off"
              % (name, "OK " if ok else "BAD", r["seconds"], r["stop"] or "none",
                 " at %.2f s" % r["stopped_at"] if r["stop"] else "", r["lowest_trunk"], r["mean_joint_error"]))
    print("Result : %s" % ("PASS, every case behaved" if ok_all else "FAIL, see BAD above"))
    return ok_all


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", help="general policy folder")
    ap.add_argument("take", help="a recorded suit take (.jsonl) the policy never trained on")
    args = ap.parse_args(raw)
    if Path(sys.prefix).resolve() != lf.SIM_VENV.resolve():
        import subprocess
        return subprocess.call([str(lf.venv_python(lf.SIM_VENV)), str(Path(__file__).resolve()), *raw])
    sys.path[:0] = [str(lf.DEPLOY), str(lf.TRAINING)]
    return 0 if check(lf.load_policy(args.policy), args.take) else 1


if __name__ == "__main__":
    sys.exit(main())

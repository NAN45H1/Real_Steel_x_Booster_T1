"""Shove Lindy over in MuJoCo while it follows suit takes, and compare how hard it hits the floor with plain
Damping (what lindy_live.py does on a fall) and with fall_guard.FallGuard (brace, then Damping).

    python training/fall_check.py training/policies/general motions/takes/*.jsonl          # 128 falls, both ways
    python training/fall_check.py training/policies/general take.jsonl --n 16 --watch      # look at a few

Each fall: the policy follows a take through live_safety exactly as live (filter and stops), and at a random
moment 3-10 s in, a 0.2 s shove of 300-650 N in a random direction hits the trunk. Most shoves trip the fall
stop (as lindy_live_guarded.py: live_safety.problem, or the trunk tilted over lindy_deploy.TILT_LIMIT); from
there, either Damping or FallGuard, for 2.5 s. Measured: how fast each part of Lindy
is moving when it first touches the floor (m/s): the Inspire hands, the head, the arms, the trunk. The score
weighs them like the search did (hands x3, head x2, arms and trunk x1, squared): lower is a softer fall.
"""
import argparse
import math
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SIM_VENV = REPO / "external" / "sim-venv"
DEPLOY = REPO / "external" / "booster_deploy"

WEIGHT = {"hand": 3.0, "head": 2.0, "arm": 1.0, "trunk": 1.0}
SHOVE_SECONDS = 0.2
SHOVE_N = (300.0, 650.0)
SHOVE_AT = (3.0, 10.0)        # s into the take
AFTER_STOP = 2.5              # s watched after the stop
SEED = 7                      # the search used other seeds: these falls are new to the brace poses


def body_groups(model):
    names = [model.body(i).name for i in range(model.nbody)]
    pick = lambda f: {i for i, n in enumerate(names) if f(n)}  # noqa: E731
    return {"hand": pick(lambda n: n.endswith("inspire_hand")),
            "head": pick(lambda n: n.startswith("aahead") or n.startswith("head")),
            "arm": pick(lambda n: "shoulder" in n or "elbow" in n),
            "trunk": pick(lambda n: n in ("trunk", "waist_yaw_link"))}


def floor_bodies(model, data):
    """Bodies touching the floor (world) right now."""
    out = set()
    for c in data.contact[:data.ncon]:
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        if (b1 == 0) != (b2 == 0):
            out.add(b1 or b2)
    return out


def one_fall(policy, frames, shove_at, angle, newtons, guarded, viewer=None):
    """Follow `frames` until the shove trips the fall stop, then Damping or FallGuard. Returns None if Lindy
    rode the shove out, else {group: floor-contact speed m/s} and where it ended up."""
    import numpy as np
    import mujoco
    import mj_env
    import live_suit
    import live_safety
    import lindy_deploy
    import fall_guard
    env = mj_env.TrackingEnv(train=False)
    env.reset_standing()
    m, d = env.model, env.data
    groups = body_groups(m)
    trunk_id = m.body("trunk").id
    target = live_suit.LiveTarget(env.sim2mj, mj_env.POLICY_DT)
    lo, hi = (np.array(b, float) for b in lindy_deploy.limit_bounds())
    safe = live_safety.SafetyFilter(lo, hi, env.kp, env.effort, mj_env.POLICY_DT, kd=env.kd)
    safe.start(d.qpos[7:])
    guard = fall_guard.FallGuard(env.default_mj, lo, hi, mj_env.POLICY_DT)
    speeds, touching, v6 = dict.fromkeys(groups, 0.0), set(), np.zeros(6)
    stop_at, n, direction = None, 0, None
    push = newtons * np.array([math.cos(angle), math.sin(angle)])
    while True:
        tick = time.monotonic()
        now = n * mj_env.POLICY_DT
        if stop_at is None:
            if n >= len(frames):
                return None
            joints, speed, trunk = target(frames[n])
        d.xfrc_applied[:] = 0
        if shove_at <= now < shove_at + SHOVE_SECONDS:
            d.xfrc_applied[trunk_id, :2] = push
        if stop_at is None and (live_safety.problem(d.qpos[3:7], 0.0, trunk)
                                or max(map(abs, live_safety.tilt(d.qpos[3:7]))) > lindy_deploy.TILT_LIMIT):
            stop_at = now
            guard.start(d.qpos[7:], d.qpos[3:7])
            direction = guard.direction
        if stop_at is None:
            action = np.asarray(policy(env.observe(joints, speed, trunk)), float)
            raw = env.default_sim + action * env.action_scale_sim
            env._pd_steps(safe(raw[env.mj2sim], d.qpos[7:], d.qvel[6:]))
            env.steps += 1
            env.prev_action, env.last_action = env.last_action, action
        else:
            brace = guard() if guarded else None
            for _ in range(mj_env.DECIMATION):
                q, qd = d.qpos[7:], d.qvel[6:]
                if brace is None:     # Damping: the motors only resist motion
                    d.ctrl[:] = -env.kd * qd
                else:
                    goal, gain = brace
                    d.ctrl[:] = np.clip(gain * (env.kp * (goal - q) - env.kd * qd), -env.effort, env.effort)
                mujoco.mj_step(m, d)
            now_touching = floor_bodies(m, d)
            for b in now_touching - touching:
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
                for g, members in groups.items():
                    if b in members:
                        speeds[g] = max(speeds[g], float(np.linalg.norm(v6[3:])))
            touching = now_touching
        n += 1
        if viewer is not None:
            if not viewer.is_running():
                raise SystemExit
            viewer.cam.lookat[:] = d.qpos[:3]
            viewer.sync()
            time.sleep(max(0.0, mj_env.POLICY_DT - (time.monotonic() - tick)))
        if stop_at is not None and now - stop_at > AFTER_STOP:
            break
    score = sum(WEIGHT[g] * speeds[g] ** 2 for g in WEIGHT)
    return {"speeds": speeds, "score": score, "direction": direction, "trunk_height": float(d.qpos[2])}


def falls(takes, n, seed=SEED):
    rng = random.Random(seed)
    return [(rng.randrange(len(takes)), rng.uniform(*SHOVE_AT), rng.uniform(0, 2 * math.pi), rng.uniform(*SHOVE_N))
            for _ in range(n)]


def _job(args):
    policy_dir, frames, fall, guarded = args
    return one_fall(_job_policy(policy_dir), frames, *fall[1:], guarded)


_POLICY = {}


def _job_policy(policy_dir):
    if policy_dir not in _POLICY:
        import torch
        torch.set_num_threads(1)
        import lindy_follow
        _POLICY[policy_dir] = lindy_follow.load_policy(policy_dir)
    return _POLICY[policy_dir]


def compare(policy_dir, takes, n, workers, watch=False):
    """Every fall twice, Damping and FallGuard. Returns printable lines."""
    import itertools
    import numpy as np
    import lindy_follow
    seconds = SHOVE_AT[1] + 1.0
    frames = [list(itertools.islice(lindy_follow.take_frames(t), int(seconds * 50))) for t in takes]
    plan = falls(takes, n)
    results = {}
    for guarded in (False, True):
        jobs = [(policy_dir, frames[f[0]], f, guarded) for f in plan]
        if watch:
            import mujoco.viewer  # noqa: F401
            results[guarded] = [_watch_job(j) for j in jobs]
        else:
            import os
            from multiprocessing import Pool
            os.environ["OMP_NUM_THREADS"] = "1"   # one thread per process: 4 processes x N threads crawl
            with Pool(workers) as pool:
                results[guarded] = pool.map(_job, jobs)
    both = [(a, b) for a, b in zip(results[False], results[True]) if a is not None and b is not None]
    lines = ["%d shoves, %d tripped the fall stop (the rest Lindy rode out)" % (n, len(both))]
    lines.append("%-10s %6s %6s %6s %6s %6s" % ("", "hands", "head", "arms", "trunk", "score"))
    for name, k in (("Damping", 0), ("FallGuard", 1)):
        mean = lambda g: float(np.mean([r[k]["speeds"][g] for r in both]))  # noqa: E731
        lines.append("%-10s %6.2f %6.2f %6.2f %6.2f %6.1f   (m/s at floor contact, mean)" % (
            name, mean("hand"), mean("head"), mean("arm"), mean("trunk"), np.mean([r[k]["score"] for r in both])))
    better = sum(r[1]["score"] < r[0]["score"] for r in both)
    lines.append("FallGuard softer in %d of %d falls" % (better, len(both)))
    for direction in ("front", "back", "side"):
        sub = [r for r in both if r[1]["direction"] == direction]
        if sub:
            lines.append("  %-5s %3d falls: score %.1f -> %.1f" % (direction, len(sub),
                         np.mean([r[0]["score"] for r in sub]), np.mean([r[1]["score"] for r in sub])))
    return lines


def _watch_job(job):
    import mujoco.viewer
    import mj_env
    policy_dir, frames, fall, guarded = job
    env = mj_env.TrackingEnv(train=False)
    with mujoco.viewer.launch_passive(env.model, env.data) as v:
        return one_fall(_job_policy(policy_dir), frames, *fall[1:], guarded, viewer=v)


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", help="general policy folder (policy.pt)")
    ap.add_argument("takes", nargs="+", help="suit takes (.jsonl) at least %.0f s long" % (SHOVE_AT[1] + 1))
    ap.add_argument("--n", type=int, default=128, help="number of shoves")
    ap.add_argument("--workers", type=int, default=4, help="CPU processes")
    ap.add_argument("--watch", action="store_true", help="show each fall in a MuJoCo window (slow; use a small --n)")
    args = ap.parse_args(raw)
    if args.n < 1:
        ap.error("--n must be at least 1")
    if Path(sys.prefix).resolve() != SIM_VENV.resolve():
        py = SIM_VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        if not (py.exists() and DEPLOY.exists()):
            print("Set up first:  python training/setup_env.py sim")
            return 1
        return subprocess.call([str(py), str(Path(__file__).resolve()), *raw])
    sys.path[:0] = [str(DEPLOY), str(Path(__file__).resolve().parent)]
    print("\n".join(compare(str(Path(args.policy).resolve()), args.takes, args.n, args.workers, args.watch)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

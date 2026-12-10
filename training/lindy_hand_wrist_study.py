"""How much do Lindy's wrists and hands upset the body policy's balance? A MuJoCo study on the custom-arm model.

    python training/lindy_hand_wrist_study.py policies/general motions/lafan1_heldout          # every condition
    python training/lindy_hand_wrist_study.py policies/general motions/lafan1_heldout --only speed
    python training/lindy_hand_wrist_study.py ... --json logs/hand_wrist_study.json

Runs a 23-joint follow-me policy (it133,750 = policies/general) on every held-out motion with mj_env27 (custom
wrist + Inspire hand on both arms) under these conditions, a few seeds each, and counts how often it stays up:

  still            wrists held at 0 (the arms model's own baseline)
  speed <v>        wrists on random smooth targets (mj_env27's training targets), speed capped at v rad/s
                   (inf = no cap: mj_env27's own targets, commanded peaks up to ~19 rad/s)
  hold <kg>        an object of <kg> held in each hand (mass added to the hand body), wrists moving at 3 rad/s
  light            control: wrists still, everything past each elbow scaled down to the stock forearm's mass
                   (0.329 kg), so "heavy hands" and "moving hands" can be told apart

The fingers are not simulated (Inspire's published model has placeholder masses). Even if they weighed 0.2 kg per
hand and their CoM moved 5 cm on closing, the whole robot's (34 kg) CoM would move 0.3 mm: nothing for balance.

New file: mj_env27.py, lindy_finetune27.py and every runner stay as they are.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "external" / "booster_deploy"), str(REPO / "training")]

SEEDS = 3
SPEEDS = (1.0, 2.0, 3.0, 5.0, float("inf"))       # rad/s
HOLDS = (0.0, 0.25, 0.5, 1.0, 1.5)                # kg in EACH hand
HOLD_SPEED = 3.0
STOCK_FOREARM_KG = 0.329                          # T1_23dof.xml elbow_yaw_link
PAST_ELBOW = ("wrist_mount", "wrist_roll_link", "wrist_pitch_link", "inspire_hand")


def conditions(only=None):
    still = {"moving": False, "speed": 0.0, "hold": 0.0, "arm_kg": None}
    out = [("still", still), ("light", {**still, "arm_kg": STOCK_FOREARM_KG})]
    out += [("speed %g" % v, {**still, "moving": True, "speed": v}) for v in SPEEDS]
    out += [("hold %g kg" % h, {**still, "moving": True, "speed": HOLD_SPEED, "hold": h}) for h in HOLDS]
    return [c for c in out if only is None or c[0].startswith(only)]


def run_one(job):
    """One motion, one condition, one seed -> (stayed up, lost track, seconds, joint RMS error, wrist RMS error).
    Stayed up = the trunk never dropped below lindy_follow's MIN_TRUNK_HEIGHT (the exams' fall test). Lost track =
    mj_env's training termination fired (trunk or a hand/foot 25 cm off the motion): stricter, not a fall."""
    import torch
    import lindy_finetune27
    import lindy_follow
    import mj_env27
    policy, motion, cond, seed = job
    torch.set_num_threads(1)
    ac = lindy_finetune27.from_policy(torch, policy)
    env = mj_env27.TrackingEnv27(Path(motion), train=False)
    if cond["arm_kg"] is not None:
        for side in ("left", "right"):
            ids = [env.model.body("%s_%s" % (side, n)).id for n in PAST_ELBOW]
            scale = cond["arm_kg"] / env.model.body_mass[ids].sum()
            env.model.body_mass[ids] *= scale
            env.model.body_inertia[ids] *= scale
    if cond["hold"]:
        for b in env.hand_bodies:
            scale = (env.model.body_mass[b] + cond["hold"]) / env.model.body_mass[b]
            env.model.body_mass[b] *= scale
            env.model.body_inertia[b] *= scale
    obs, _ = env.reset(seed=seed)
    env.wrist_moving = cond["moving"]
    step_cap = cond["speed"] * mj_env27.POLICY_DT
    joint_err, wrist_err, lost, fell = [], [], False, False
    with torch.no_grad():
        while True:
            a = ac.actor(ac.obs_norm(torch.tensor(obs)[None]))[0].numpy()
            obs, _, off, trunc, info = env.step(a)
            joint_err.append(info["errors"]["joint_pos"])
            wrist_err.append(info["errors"]["wrist_pos"])
            lost |= off
            fell = env.data.qpos[2] < lindy_follow.MIN_TRUNK_HEIGHT
            if fell or env.t >= env.motion.frames - 1:
                break
            before = env.wrist_cmd.copy()
            env._advance_wrist_cmd()
            env.wrist_cmd = before + np.clip(env.wrist_cmd - before, -step_cap, step_cap)
    return (not fell, lost, env.steps * mj_env27.POLICY_DT, float(np.sqrt(np.mean(joint_err))),
            float(np.sqrt(np.mean(wrist_err))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("motions", help="folder of held-out .npz motions")
    ap.add_argument("--only", help="run only conditions starting with this (still, speed, hold)")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    ap.add_argument("--json", help="also write the results here")
    args = ap.parse_args()

    motions = sorted(Path(args.motions).glob("*.npz"))
    if not motions:
        raise SystemExit("no .npz motions in %s" % args.motions)
    results = {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for name, cond in conditions(args.only):
            t0 = time.time()
            seeds = range(args.seeds) if cond["moving"] else range(1)
            jobs = [(args.policy, str(m), cond, s) for m in motions for s in seeds]
            out = pool.map(run_one, jobs)
            up, lost = sum(o[0] for o in out), sum(o[1] for o in out)
            fell = sorted({Path(j[1]).stem for j, o in zip(jobs, out) if not o[0]})
            results[name] = {"up": up, "lost_track": lost, "runs": len(out),
                             "joint_rms": float(np.mean([o[3] for o in out])),
                             "wrist_rms": float(np.mean([o[4] for o in out])), "fell_on": fell, **cond}
            print("%-12s stayed up %3d of %3d  lost track %3d  joint err %.3f rad  wrist off target %.3f rad  (%.0f s)"
                  "  fell: %s" % (name, up, len(out), lost, results[name]["joint_rms"], results[name]["wrist_rms"],
                                  time.time() - t0, ", ".join(fell) or "-"), flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"policy": args.policy, "results": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()

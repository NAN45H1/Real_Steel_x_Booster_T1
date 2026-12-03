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
    args = ap.parse_args(raw)

    if Path(sys.prefix).resolve() != SIM_VENV.resolve():
        py = venv_python(SIM_VENV)
        if not (py.exists() and DEPLOY.exists()):
            print("Set up first:  python training/setup_env.py sim")
            return 1
        return subprocess.call([str(py), str(Path(__file__).resolve()), *raw])
    sys.path[:0] = [str(DEPLOY), str(TRAINING)]
    source = args.take if args.cmd == "take" else args.motion
    frames = take_frames(source) if args.cmd == "take" else motion_frames(source)
    r = follow(load_policy(args.policy), frames, watch=args.watch)
    report(r)
    write_check(args.policy, source, r)
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

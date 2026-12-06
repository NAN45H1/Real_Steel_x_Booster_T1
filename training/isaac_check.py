"""Second opinion from another physics engine: run a MuJoCo-trained policy in Isaac Lab (PhysX), on Lindy's model
with the weighed wrists and hands, following T1 motions, and report whether it stays up.

Training here is in MuJoCo (lindy_gpu_train.py). A policy that only works because of one engine's quirks falls in
the other, so a policy that stays up in both is a safer bet for the real robot. Uses Booster's own Isaac Lab
BeyondMimic T1 task (booster_train, Play: no pushes) with T1_23dof_lindy.urdf (lindy_robot.build_urdf) and the
policy's own observation/action convention, which is booster_train's.

    python training/isaac_check.py training/policies/general training/motions/lafan1_heldout/*.npz
    python training/isaac_check.py training/policies/general training/motions/t1_dance.npz --video

Run with external/gpu-venv's Python (setup_env.py gpu); --video writes MP4s to training/logs/isaac_check/.
Not checked here: live_safety's filter (the policy trained with it; in Isaac its targets go straight to the motors).
"""
import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("policy", help="folder with policy.pt (TorchScript, as lindy_gpu_train.py export writes)")
ap.add_argument("motions", nargs="+", help="T1 motions .npz (booster_train / mj_motion format)")
ap.add_argument("--stock", action="store_true", help="Booster's stock T1 (no hands): to check this script with "
                "Booster's own Isaac-trained t1_dance policy")
ap.add_argument("--video", action="store_true", help="record each run to training/logs/isaac_check/")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if len(args.motions) > 1:   # a second Isaac Lab env in one process hangs: one process per motion
    import re
    import subprocess
    up, rest = 0, [a for a in sys.argv[1:] if a not in args.motions]
    for m in args.motions:
        out = subprocess.run([sys.executable, __file__, *rest, m], capture_output=True, text=True).stdout
        line = [ln for ln in out.splitlines() if re.match(r"^\S+\s+(UP|FELL) ", ln)]
        print(line[0] if line else "%-32s ERROR (see: python %s %s %s)" % (Path(m).stem, __file__, args.policy, m),
              flush=True)
        up += bool(line) and " UP " in line[0]
    print("Isaac Lab: stayed up on %d of %d" % (up, len(args.motions)), flush=True)
    sys.exit(0)
args.headless = True
if args.video:
    args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
import booster_train.tasks  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lindy_robot  # noqa: E402

TASK = "Booster-T1-MotionTracking-v0-Play"
FELL_Z = 0.35   # m: trunk this low = on the floor
OUT = Path(__file__).resolve().parent / "logs" / "isaac_check"


def run(policy, motion):
    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    if not args.stock:
        cfg.scene.robot.spawn.asset_path = str(lindy_robot.urdf_path())
    cfg.commands.motion.motion_file = str(Path(motion).resolve())
    # judge falls here (trunk height, tilt) the way lindy_follow.py does, not by the training terminations
    for name in list(vars(cfg.terminations)):
        if name != "time_out" and not name.startswith("_"):
            setattr(cfg.terminations, name, None)
    frames = len(np.load(motion)["joint_pos"])
    cfg.episode_length_s = frames / 50.0 + 1.0
    env = gym.make(TASK, cfg=cfg, render_mode="rgb_array" if args.video else None)
    if args.video:
        OUT.mkdir(parents=True, exist_ok=True)
        env = gym.wrappers.RecordVideo(env, str(OUT), name_prefix=Path(motion).stem, episode_trigger=lambda e: e == 0,
                                       video_length=frames, disable_logger=True)
    obs, _ = env.reset()
    robot = env.unwrapped.scene["robot"]
    trunk = robot.find_bodies("trunk")[0][0]
    fell_at, err = None, []
    with torch.inference_mode():
        for i in range(frames - 1):
            obs, _, terminated, truncated, _ = env.step(policy(obs["policy"]))
            cmd = env.unwrapped.command_manager.get_term("motion")
            err.append(float((robot.data.joint_pos - cmd.joint_pos).abs().mean()))
            z = float(robot.data.body_pos_w[0, trunk, 2] - env.unwrapped.scene.env_origins[0, 2])
            up_z = float(robot.data.projected_gravity_b[0, 2])   # -1 upright
            if z < FELL_Z or up_z > -0.5:   # on the floor, or tilted past 60 deg
                fell_at = (i + 1) / 50.0
                break
    env.close()
    return fell_at, frames / 50.0, float(np.mean(err)) if err else 0.0


def main():
    policy = torch.jit.load(str(Path(args.policy) / "policy.pt"), map_location="cuda:0").eval()
    up = 0
    for m in args.motions:
        fell_at, length, err = run(policy, m)
        up += fell_at is None
        print("%-32s %s %5.1f of %5.1f s, %.3f rad off" % (
            Path(m).stem, "UP  " if fell_at is None else "FELL", fell_at or length, length, err), flush=True)
    print("Isaac Lab: stayed up on %d of %d" % (up, len(args.motions)), flush=True)


if __name__ == "__main__":
    main()
    app.close()

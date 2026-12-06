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
            if bool(terminated.any()) or float(robot.data.body_pos_w[0, trunk, 2]) < FELL_Z:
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

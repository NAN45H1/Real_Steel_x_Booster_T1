"""Train Lindy (Booster T1) in MuJoCo on this PC's CPU: one motion, or a general policy that follows anyone.

One motion (it learns that move):
    python training/lindy_mj_train.py motion my_move.csv              # T1 CSV (50 fps) -> training/motions/my_move.npz
    python training/lindy_mj_train.py play my_move                    # watch the motion itself (no physics)
    python training/lindy_mj_train.py train my_move                   # PPO, one process per CPU core; Ctrl+C to stop
    python training/lindy_mj_train.py train my_move --resume          # continue from the last checkpoint
    python training/lindy_mj_train.py export my_move                  # -> training/policies/my_move/
    python training/lindy_sim2sim.py check training/policies/my_move  # pass/fail in booster_deploy's MuJoCo

A general policy (it learns to follow whatever target pose it is given, so it can follow you live):
    python training/lindy_mj_train.py motion training/motions gmr_out --library general  # every .csv/.pkl -> motions/general/
    python training/lindy_mj_train.py train general
    python training/lindy_mj_train.py export general
    python training/lindy_follow.py motion training/policies/general held_out.npz      # a motion it never saw
    python training/lindy_follow.py suit training/policies/general                     # you, live, in MuJoCo

The environment (mj_env.py) is booster_train's BeyondMimic T1 task ported to MuJoCo, with the same
observation and action layout, so an exported policy runs in booster_deploy and on the robot exactly like
one trained in Isaac Lab. PPO is stable-baselines3's.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO / "training"
EXTERNAL = REPO / "external"
SIM_VENV = EXTERNAL / "sim-venv"
DEPLOY = EXTERNAL / "booster_deploy"
MOTIONS = TRAINING / "motions"
POLICIES = TRAINING / "policies"
RUNS = TRAINING / "logs" / "mj"

ROLLOUT_STEPS = 1024      # per env per update
CHECKPOINT_EVERY = 1_000_000  # env steps


def venv_python(venv):
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def motion_file(name):
    """training/motions/<name>.npz (one motion) or training/motions/<name>/ (a library)."""
    npz, library = MOTIONS / (name + ".npz"), MOTIONS / name
    if npz.is_file():
        return npz
    if library.is_dir():
        return library
    raise SystemExit("no motion or library %s; make it first: python training/lindy_mj_train.py motion ..." % name)


# ---------------------------------------------------------------- commands

def cmd_motion(args):
    """One source -> training/motions/<name>.npz. --library NAME -> every source into training/motions/NAME/."""
    import mj_motion
    sources = []
    for src in map(Path, args.sources):
        sources += sorted(p for p in src.rglob("*") if p.suffix in (".csv", ".pkl")) if src.is_dir() else [src]
    if not sources:
        raise SystemExit("no .csv or .pkl motions in %s" % " ".join(args.sources))
    if args.library is None and len(sources) > 1:
        raise SystemExit("%d motions: give --library NAME to put them in one training library" % len(sources))
    seconds = 0.0
    for src in sources:
        out = MOTIONS / args.library / (src.stem + ".npz") if args.library else MOTIONS / (src.stem + ".npz")
        m = mj_motion.convert(src, out, args.fps)
        seconds += len(m["joint_pos"]) / mj_motion.FPS
        print("%s (%.1f s)" % (out, len(m["joint_pos"]) / mj_motion.FPS))
    name = args.library or sources[0].stem
    print("Motion%s saved: %.1f s in all\nNext:  python training/lindy_mj_train.py train %s"
          % ("s" if args.library else "", seconds, name))


def cmd_play(args):
    import time
    import mujoco
    import mujoco.viewer
    import mj_env
    env = mj_env.TrackingEnv(motion_file(args.name), train=False)
    m, model, data = env.motion, env.model, env.data
    print("Playing %s: %d frames. Close the window to stop." % (args.name, m.frames))
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            for t in range(m.frames):
                if not viewer.is_running():
                    break
                data.qpos[:3] = m.body_pos[t, env.anchor_motion]
                data.qpos[3:7] = m.body_quat[t, env.anchor_motion]
                data.qpos[7:] = m.joint_pos[t][env.mj2sim]
                mujoco.mj_kinematics(model, data)
                viewer.cam.lookat[:] = data.qpos[:3]
                viewer.sync()
                time.sleep(mj_env.POLICY_DT)


def make_envs(motion, n):
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv
    import mj_env
    return make_vec_env(mj_env.TrackingEnv, n_envs=n, env_kwargs={"motion_path": str(motion)},
                        vec_env_cls=SubprocVecEnv if n > 1 else None)


def latest_checkpoint(run):
    ckpts = sorted(run.glob("model_*.zip"), key=lambda p: int(p.stem.split("_")[1]))
    if not ckpts:
        raise SystemExit("no checkpoint in %s yet" % run)
    return ckpts[-1]


def save(model, run):
    path = run / ("model_%d.zip" % model.num_timesteps)
    model.save(path)
    model.get_env().save(str(path.with_suffix(".norm.pkl")))
    return path


def cmd_train(args):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecNormalize

    motion = motion_file(args.name)
    run = RUNS / args.name
    run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    envs = make_envs(motion, args.envs)
    if args.resume:
        ckpt = latest_checkpoint(run)
        envs = VecNormalize.load(str(ckpt.with_suffix(".norm.pkl")), envs)
        model = PPO.load(ckpt, env=envs, device="cpu")
        print("Resuming from %s" % ckpt)
    else:
        envs = VecNormalize(envs, norm_obs=True, norm_reward=False, clip_obs=10.0)
        # booster_train's rsl_rl settings where stable-baselines3 has them (agents/rsl_rl_ppo_cfg.py)
        model = PPO("MlpPolicy", envs, device="cpu", n_steps=ROLLOUT_STEPS, batch_size=ROLLOUT_STEPS * args.envs // 4,
                    n_epochs=5, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005,
                    vf_coef=1.0, max_grad_norm=1.0, target_kl=0.02, verbose=1,
                    policy_kwargs={"net_arch": {"pi": [512, 256, 128], "vf": [512, 256, 128]},
                                   "activation_fn": torch.nn.ELU, "log_std_init": 0.0})

    class Checkpoints(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next = (model.num_timesteps // CHECKPOINT_EVERY + 1) * CHECKPOINT_EVERY

        def _on_step(self):
            if self.num_timesteps >= self.next:
                print("checkpoint: %s" % save(self.model, run), flush=True)
                self.next += CHECKPOINT_EVERY
            return True

    print("Training %s with %d CPU processes. Ctrl+C stops and saves." % (args.name, args.envs))
    try:
        model.learn(total_timesteps=args.steps, callback=Checkpoints(), reset_num_timesteps=not args.resume,
                    progress_bar=False)
    except KeyboardInterrupt:
        print("\nStopped.")
    print("Saved %s\nExport it with:  python training/lindy_mj_train.py export %s" % (save(model, run), args.name))
    envs.close()


def torchscript_actor(model, norm):
    """The TorchScript module booster_deploy loads: normalise obs -> actor -> mean action."""
    import torch

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.tensor(norm.obs_rms.mean, dtype=torch.float32))
            self.register_buffer("std", torch.tensor((norm.obs_rms.var + norm.epsilon) ** 0.5, dtype=torch.float32))
            self.clip = float(norm.clip_obs)
            self.net = model.policy.mlp_extractor.policy_net
            self.head = model.policy.action_net

        def forward(self, obs):
            x = torch.clamp((obs - self.mean) / self.std, -self.clip, self.clip)
            return self.head(self.net(x))

    actor = Actor().eval()
    return torch.jit.trace(actor, torch.zeros(1, len(norm.obs_rms.mean)))


def cmd_export(args):
    import shutil
    import pickle
    from stable_baselines3 import PPO
    import mj_env

    run = RUNS / args.name
    ckpt = latest_checkpoint(run)
    model = PPO.load(ckpt, device="cpu")
    with open(ckpt.with_suffix(".norm.pkl"), "rb") as f:
        norm = pickle.load(f)
    if model.observation_space.shape != (mj_env.OBS_SIZE,):
        raise SystemExit("checkpoint observation size %s != %d" % (model.observation_space.shape, mj_env.OBS_SIZE))
    dest = POLICIES / args.name
    dest.mkdir(parents=True, exist_ok=True)
    torchscript_actor(model, norm).save(str(dest / "policy.pt"))
    motion = motion_file(args.name)
    if motion.is_file():  # one motion: lindy_sim2sim.py check plays it
        shutil.copyfile(motion, dest / "motion.npz")
    info = {"motion": args.name, "trained_in": "MuJoCo (mj_env.py, stable-baselines3 PPO)",
            "env_steps": int(model.num_timesteps), "checkpoint": str(ckpt.relative_to(REPO)),
            "exported": datetime.datetime.now().isoformat(timespec="seconds")}
    (dest / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Policy ready: %s (%d env steps)" % (dest, model.num_timesteps))
    rel = dest.relative_to(REPO).as_posix()
    if motion.is_file():
        print("Check it:  python training/lindy_sim2sim.py check %s" % rel)
    else:
        print("Check it on a motion it never saw:  python training/lindy_follow.py motion %s <clip.npz>\n"
              "Follow your suit in MuJoCo:  python training/lindy_follow.py suit %s" % (rel, rel))


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("motion", help="turn T1 motion CSVs or GMR .pkl files into training .npz files")
    m.add_argument("sources", nargs="+", help="files or folders of .csv / .pkl motions")
    m.add_argument("--fps", type=float, default=50, help="frame rate of CSVs (rokoko_to_t1's and Booster's are 50)")
    m.add_argument("--library", help="put every motion in training/motions/LIBRARY/ to train one general policy")
    p = sub.add_parser("play", help="watch the motion on the T1 model, no physics")
    p.add_argument("name")
    t = sub.add_parser("train", help="train a policy that copies the motion")
    t.add_argument("name")
    t.add_argument("--envs", type=int, default=os.cpu_count(), help="simulations in parallel (default: CPU cores)")
    t.add_argument("--steps", type=int, default=200_000_000, help="stop after this many env steps")
    t.add_argument("--resume", action="store_true", help="continue from the newest checkpoint")
    e = sub.add_parser("export", help="export the newest checkpoint for lindy_sim2sim.py and the robot")
    e.add_argument("name")
    args = ap.parse_args(raw)

    if Path(sys.prefix).resolve() != SIM_VENV.resolve():
        py = venv_python(SIM_VENV)
        if not (py.exists() and DEPLOY.exists()):
            print("Set up first:  python training/setup_env.py sim")
            return 1
        return subprocess.call([str(py), str(Path(__file__).resolve()), *raw])
    sys.path[:0] = [str(DEPLOY), str(TRAINING)]
    {"motion": cmd_motion, "play": cmd_play, "train": cmd_train, "export": cmd_export}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

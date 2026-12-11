"""Train (or smoke-test) the shared two-robot box policy in Isaac Lab. Run with the Isaac Lab Python, headless:

    python training/collab/collab_train.py smoke LIB_DIR --num_envs 64            # build, step 200 frames, print, exit
    python training/collab/collab_train.py train LIB_DIR --num_envs 8192 --headless
    python training/collab/collab_train.py train LIB_DIR --resume training/logs/collab/<run>/model_5000.pt

LIB_DIR is a collab_library.py folder (a.npz, b.npz, object.npz of all clips); scene i plays clip i % clips.
Logs and checkpoints: training/logs/collab/<time>/.
PPO settings are booster_train's T1 ones (BasePPORunnerCfg), with the policy and critic fed by shared_policy.py.
"""
import argparse
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cmd", choices=["smoke", "train"])
ap.add_argument("library", type=Path)
ap.add_argument("--num_envs", type=int, required=True)
ap.add_argument("--max_iterations", type=int, default=30000)
ap.add_argument("--resume", type=Path, help="checkpoint to continue from")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from booster_train.tasks.manager_based.beyond_mimic.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collab_env import CollabBoxEnvCfg  # noqa: E402
from shared_policy import SharedPolicyEnv  # noqa: E402

LOGS = Path(__file__).resolve().parents[1] / "logs" / "collab"


@configclass
class CollabPPOCfg(BasePPORunnerCfg):
    experiment_name = "collab_box"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}


def make_env() -> ManagerBasedRLEnv:
    cfg = CollabBoxEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.set_library(args.library)
    return ManagerBasedRLEnv(cfg=cfg)


def smoke(env: ManagerBasedRLEnv) -> None:
    """Zero actions (hold the default pose) for 200 control steps; print what each manager produced."""
    shared = SharedPolicyEnv(env)
    obs, _ = shared.reset()
    print("agents %d, actions %d, policy obs %s, critic obs %s"
          % (shared.num_envs, shared.num_actions, tuple(obs["policy"].shape), tuple(obs["critic"].shape)))
    dones = 0
    for _ in range(200):
        obs, rew, done, extras = shared.step(torch.zeros(shared.num_envs, shared.num_actions, device=shared.device))
        dones += int(done.sum())
    if not torch.isfinite(obs["policy"]).all() or not torch.isfinite(rew).all():
        raise RuntimeError("non-finite observation or reward")
    print("200 steps OK: mean reward %.3f, episode ends %d" % (float(rew.mean()), dones // 2))
    for name, value in extras.get("log", {}).items():
        print("  %s %s" % (name, float(value) if torch.is_tensor(value) else value))


def train(env: ManagerBasedRLEnv) -> None:
    agent = CollabPPOCfg()
    agent.max_iterations = args.max_iterations
    log_dir = LOGS / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    runner = OnPolicyRunner(SharedPolicyEnv(env, clip_actions=agent.clip_actions), agent.to_dict(),
                            log_dir=str(log_dir), device=agent.device)
    if args.resume:
        runner.load(str(args.resume))
    dump_yaml(str(log_dir / "params" / "env.yaml"), env.cfg)
    dump_yaml(str(log_dir / "params" / "agent.yaml"), agent)
    (log_dir / "params" / "library.txt").write_text(str(args.library.resolve()))
    runner.learn(num_learning_iterations=agent.max_iterations, init_at_random_ep_len=True)


def main() -> None:
    env = make_env()
    smoke(env) if args.cmd == "smoke" else train(env)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import os
        import traceback
        traceback.print_exc()
        os._exit(1)   # Isaac Sim's shutdown would otherwise exit 0
    app.close()

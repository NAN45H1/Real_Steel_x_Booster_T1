"""Train Lindy (Booster T1) on an NVIDIA GPU in MuJoCo Warp: thousands of simulations at once (a GTX 1650 is enough).

    python training/setup_env.py warp                              # once: CUDA PyTorch + MuJoCo Warp
    python training/lindy_gpu_train.py train boxing_t1             # training/motions/boxing_t1.npz, Ctrl+C stops and saves
    python training/lindy_gpu_train.py train general               # a motion library -> one general policy
    python training/lindy_gpu_train.py train boxing_t1 --resume    # continue from the newest checkpoint
    python training/lindy_gpu_train.py export boxing_t1            # -> training/policies/boxing_t1/
    python training/lindy_sim2sim.py check training/policies/boxing_t1

Motions are made with lindy_mj_train.py motion, exactly as for CPU training. The environment is
mjw_env.py (mj_env.py's task on the GPU) and PPO is written here in PyTorch, with booster_train's
rsl_rl settings (24 steps per world per update, 5 epochs, 4 mini-batches, adaptive learning rate).
The exported policy.pt has the same inputs and outputs as lindy_mj_train.py's, so lindy_sim2sim.py,
lindy_follow.py, lindy_live.py and the robot load it the same way.
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO / "training"
EXTERNAL = REPO / "external"
WARP_VENV = EXTERNAL / "warp-venv"
DEPLOY = EXTERNAL / "booster_deploy"
MOTIONS = TRAINING / "motions"
POLICIES = TRAINING / "policies"
RUNS = TRAINING / "logs" / "mjw"

# booster_train agents/rsl_rl_ppo_cfg.py (rsl_rl defaults where it sets nothing)
STEPS_PER_ENV = 24
EPOCHS = 5
MINIBATCHES = 4
LR = 1e-3
DESIRED_KL = 0.01
CLIP = 0.2
GAMMA = 0.99
LAM = 0.95
ENTROPY = 0.005
VALUE_COEF = 1.0
MAX_GRAD_NORM = 1.0
HIDDEN = [512, 256, 128]
INIT_STD = 1.0
OBS_CLIP = 10.0
CHECKPOINT_EVERY = 250   # iterations


def venv_python(venv):
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def motion_file(name):
    npz, library = MOTIONS / (name + ".npz"), MOTIONS / name
    if npz.is_file():
        return npz
    if library.is_dir():
        return library
    raise SystemExit("no motion or library %s; make it first: python training/lindy_mj_train.py motion ..." % name)


# ---------------------------------------------------------------- networks

def build(torch):
    nn = torch.nn

    def mlp(i, o):
        layers, d = [], i
        for h in HIDDEN:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        return nn.Sequential(*layers, nn.Linear(d, o))

    class Normalizer(nn.Module):
        """Running mean and variance of the observations (rsl_rl's EmpiricalNormalization)."""

        def __init__(self, size):
            super().__init__()
            self.register_buffer("mean", torch.zeros(size))
            self.register_buffer("var", torch.ones(size))
            self.register_buffer("count", torch.tensor(1e-4))

        def update(self, x):
            m, v, c = x.mean(0), x.var(0, unbiased=False), x.shape[0]
            tot = self.count + c
            delta = m - self.mean
            self.mean += delta * c / tot
            self.var = (self.var * self.count + v * c + delta ** 2 * self.count * c / tot) / tot
            self.count = tot

        def forward(self, x):
            return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -OBS_CLIP, OBS_CLIP)

    class ActorCritic(nn.Module):
        def __init__(self, obs, act):
            super().__init__()
            self.obs_norm, self.critic_norm = Normalizer(obs), Normalizer(obs)
            self.actor, self.critic = mlp(obs, act), mlp(obs, 1)
            self.log_std = nn.Parameter(torch.full((act,), float(torch.log(torch.tensor(INIT_STD)))))

        def dist(self, obs):
            return torch.distributions.Normal(self.actor(self.obs_norm(obs)), self.log_std.exp())

        def value(self, critic_obs):
            return self.critic(self.critic_norm(critic_obs)).squeeze(-1)

    return ActorCritic


# ---------------------------------------------------------------- train

def save(run, ac, opt, it, env_steps, lr, bin_failed):
    import torch
    path = run / ("model_%d.pt" % it)
    torch.save({"model": ac.state_dict(), "optimizer": opt.state_dict(), "iteration": it, "env_steps": env_steps,
                "lr": lr, "bin_failed": bin_failed.cpu()}, path)
    return path


def latest_checkpoint(run):
    ckpts = sorted(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not ckpts:
        raise SystemExit("no checkpoint in %s yet" % run)
    return ckpts[-1]


def cmd_train(args):
    import torch
    import mjw_env
    from mj_env import OBS_SIZE

    motion = motion_file(args.name)
    run = RUNS / args.name
    run.mkdir(parents=True, exist_ok=True)
    focus = tuple(x for x in args.focus.split(",") if x)
    env = mjw_env.WarpTrackingEnv(motion, args.envs, seed=args.seed, focus=focus, focus_weight=args.focus_weight)
    if focus:
        print("focus: clips starting with %s picked %.1fx as often" % (", ".join(focus), args.focus_weight))
    dev = env.dev
    ac = build(torch)(OBS_SIZE, 23).to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=LR)
    it, env_steps, lr = 0, 0, LR
    if args.resume:
        ckpt = Path(args.start_from) if args.start_from else latest_checkpoint(run)
        s = torch.load(ckpt, map_location=dev)
        ac.load_state_dict(s["model"])
        opt.load_state_dict(s["optimizer"])
        it, env_steps, lr = s["iteration"], s["env_steps"], s["lr"]
        if s["bin_failed"].shape == env.bin_failed.shape:
            env.bin_failed.copy_(s["bin_failed"].to(dev))
        else:   # the motion library changed (clips added): failure statistics start over
            print("motion library changed (%d -> %d bins): adaptive sampling starts over"
                  % (len(s["bin_failed"]), len(env.bin_failed)))
        print("Resuming from %s" % ckpt)
    n, T = args.envs, STEPS_PER_ENV
    buf = {k: torch.zeros((T, n) + s, device=dev) for k, s in
           [("obs", (OBS_SIZE,)), ("critic", (OBS_SIZE,)), ("act", (23,)), ("mu", (23,)), ("std", (23,)),
            ("logp", ()), ("val", ()), ("rew", ()), ("done", ())]}
    env.reset()
    obs, critic = env.obs()
    ep_ret = torch.zeros(n, device=dev)
    ep_len = torch.zeros(n, device=dev)
    done_ret, done_len = [], []
    print("Training %s on %s with %d simulations. Ctrl+C stops and saves." % (args.name, torch.cuda.get_device_name(),
                                                                               n), flush=True)
    t_start = time.time()
    try:
        while env_steps < args.steps:
            t0 = time.time()
            terms_sum = {}
            with torch.no_grad():
                for k in range(T):
                    ac.obs_norm.update(obs)
                    ac.critic_norm.update(critic)
                    d = ac.dist(obs)
                    a = d.sample()
                    buf["obs"][k], buf["critic"][k], buf["act"][k] = obs, critic, a
                    buf["logp"][k], buf["val"][k] = d.log_prob(a).sum(-1), ac.value(critic)
                    buf["mu"][k], buf["std"][k] = d.mean, d.stddev
                    obs, critic, r, fell, timed_out, terms = env.step(a)
                    # a timed-out episode was cut short, not failed: bootstrap its value (rsl_rl does the same)
                    r = r + GAMMA * ac.value(env.final_critic) * timed_out.float()
                    buf["rew"][k], buf["done"][k] = r, (fell | timed_out).float()
                    for key, v in terms.items():
                        terms_sum[key] = terms_sum.get(key, 0.0) + float(v) / T
                    ep_ret += r
                    ep_len += 1
                    ended = (fell | timed_out)
                    if bool(ended.any()):
                        done_ret.extend(ep_ret[ended].tolist())
                        done_len.extend(ep_len[ended].tolist())
                        ep_ret[ended], ep_len[ended] = 0.0, 0.0
                last_val = ac.value(critic)
                adv = torch.zeros_like(buf["rew"])
                gae = torch.zeros(n, device=dev)
                for k in reversed(range(T)):
                    nxt = last_val if k == T - 1 else buf["val"][k + 1]
                    nonterm = 1.0 - buf["done"][k]
                    delta = buf["rew"][k] + GAMMA * nxt * nonterm - buf["val"][k]
                    gae = delta + GAMMA * LAM * nonterm * gae
                    adv[k] = gae
                ret = adv + buf["val"]
            t_collect = time.time() - t0

            flat = {k: v.reshape((T * n,) + v.shape[2:]) for k, v in buf.items()}
            flat["adv"], flat["ret"] = adv.reshape(-1), ret.reshape(-1)
            total = T * n
            mb = total // MINIBATCHES
            kl_mean, vloss_mean, clip_mean = 0.0, 0.0, 0.0
            for _ in range(EPOCHS):
                perm = torch.randperm(total, device=dev)
                for j in range(MINIBATCHES):
                    idx = perm[j * mb:(j + 1) * mb]
                    o, a, old_logp = flat["obs"][idx], flat["act"][idx], flat["logp"][idx]
                    ad = flat["adv"][idx]
                    ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                    d = ac.dist(o)
                    logp = d.log_prob(a).sum(-1)
                    with torch.no_grad():   # adaptive learning rate on the KL to the rollout policy (rsl_rl)
                        old_mu, old_std = flat["mu"][idx], flat["std"][idx]
                        kl = torch.sum(torch.log(d.stddev / old_std) + (old_std ** 2 + (old_mu - d.mean) ** 2)
                                       / (2.0 * d.stddev ** 2) - 0.5, -1).mean()
                        kl_mean += float(kl) / (EPOCHS * MINIBATCHES)
                        if kl > args.desired_kl * 2.0:
                            lr = max(1e-5, lr / 1.5)
                        elif 0.0 < kl < args.desired_kl / 2.0:
                            lr = min(args.max_lr, lr * 1.5)
                        for g in opt.param_groups:
                            g["lr"] = lr
                    ratio = torch.exp(logp - old_logp)
                    pg = torch.max(-ad * ratio, -ad * torch.clamp(ratio, 1 - CLIP, 1 + CLIP)).mean()
                    v = ac.value(flat["critic"][idx])
                    old_v, rt = flat["val"][idx], flat["ret"][idx]
                    v_clip = old_v + torch.clamp(v - old_v, -CLIP, CLIP)
                    vloss = torch.max((v - rt) ** 2, (v_clip - rt) ** 2).mean()
                    vloss_mean += vloss.detach() / (EPOCHS * MINIBATCHES)
                    clip_mean += ((ratio.detach() - 1).abs() > CLIP).float().mean() / (EPOCHS * MINIBATCHES)
                    loss = pg + VALUE_COEF * vloss - args.entropy * d.entropy().sum(-1).mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ac.parameters(), MAX_GRAD_NORM)
                    opt.step()
            it += 1
            env_steps += total
            dt = time.time() - t0
            if it % 10 == 0 or it == 1:
                r_mean = sum(done_ret) / len(done_ret) if done_ret else float("nan")
                l_mean = sum(done_len) / len(done_len) if done_len else float("nan")
                done_ret, done_len = [], []
                print("it %6d  steps %11d  %6.0f steps/s (collect %.2fs, learn %.2fs)  ep_rew %7.3f  ep_len %6.1f  "
                      "kl %.4f  lr %.1e  std %.2f  vloss %.4f  clip %.3f  %s" % (
                          it, env_steps, total / dt, t_collect, dt - t_collect, r_mean, l_mean, kl_mean, lr,
                          float(ac.log_std.detach().exp().mean()), float(vloss_mean), float(clip_mean),
                          " ".join("%s %.3f" % (k, v) for k, v in sorted(terms_sum.items()))), flush=True)
            if it % CHECKPOINT_EVERY == 0:
                print("checkpoint: %s  (%.1f h)" % (save(run, ac, opt, it, env_steps, lr, env.bin_failed),
                                                    (time.time() - t_start) / 3600), flush=True)
    except KeyboardInterrupt:
        print("\nStopped.")
    print("Saved %s\nExport it with:  python training/lindy_gpu_train.py export %s"
          % (save(run, ac, opt, it, env_steps, lr, env.bin_failed), args.name))


def torchscript_actor(torch, ac, obs_size):
    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", ac.obs_norm.mean.clone())
            self.register_buffer("std", torch.sqrt(ac.obs_norm.var + 1e-8).clone())
            self.clip = OBS_CLIP
            self.net = ac.actor

        def forward(self, obs):
            return self.net(torch.clamp((obs - self.mean) / self.std, -self.clip, self.clip))

    return torch.jit.trace(Actor().eval(), torch.zeros(1, obs_size))


def cmd_export(args):
    import torch
    from mj_env import OBS_SIZE
    run = RUNS / args.name
    ckpt = latest_checkpoint(run)
    s = torch.load(ckpt, map_location="cpu")
    ac = build(torch)(OBS_SIZE, 23)
    ac.load_state_dict(s["model"])
    dest = POLICIES / args.name
    dest.mkdir(parents=True, exist_ok=True)
    torchscript_actor(torch, ac.eval(), OBS_SIZE).save(str(dest / "policy.pt"))
    motion = motion_file(args.name)
    if motion.is_file():
        shutil.copyfile(motion, dest / "motion.npz")
    info = {"motion": args.name, "trained_in": "MuJoCo Warp on the GPU (mjw_env.py, lindy_gpu_train.py PPO)",
            "env_steps": int(s["env_steps"]), "iteration": int(s["iteration"]),
            "checkpoint": str(ckpt.relative_to(REPO)),
            "exported": datetime.datetime.now().isoformat(timespec="seconds")}
    (dest / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Policy ready: %s (%d env steps)" % (dest, s["env_steps"]))
    rel = dest.relative_to(REPO).as_posix()
    if motion.is_file():
        print("Check it:  python training/lindy_sim2sim.py check %s" % rel)
    else:
        print("Check it on a motion it never saw:  python training/lindy_follow.py motion %s <clip.npz>" % rel)


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train a policy on the GPU")
    t.add_argument("name")
    t.add_argument("--envs", type=int, default=4096, help="simulations in parallel (4096 fits a 4 GB GTX 1650)")
    t.add_argument("--steps", type=int, default=10_000_000_000, help="stop after this many env steps")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--resume", action="store_true", help="continue from the newest checkpoint")
    t.add_argument("--focus", default="", help="comma-separated clip name prefixes to practise more (e.g. fight,jumps)")
    t.add_argument("--focus-weight", type=float, default=3.0, help="how much more often --focus clips are picked")
    # polish: once nothing improves, smaller steps and less exploration from the best checkpoint, e.g.
    #   --resume --start-from training/logs/mjw/lafan1/model_133750.pt --desired-kl 0.004 --max-lr 1e-4 --entropy 0
    t.add_argument("--start-from", default="", help="with --resume: this checkpoint instead of the newest")
    t.add_argument("--desired-kl", type=float, default=DESIRED_KL, help="adaptive learning rate target KL")
    t.add_argument("--max-lr", type=float, default=1e-2, help="cap on the adaptive learning rate")
    t.add_argument("--entropy", type=float, default=ENTROPY, help="entropy bonus (exploration)")
    e = sub.add_parser("export", help="export the newest checkpoint for lindy_sim2sim.py and the robot")
    e.add_argument("name")
    args = ap.parse_args(raw)

    if Path(sys.prefix).resolve() != WARP_VENV.resolve():
        py = venv_python(WARP_VENV)
        if not (py.exists() and DEPLOY.exists()):
            print("Set up first:  python training/setup_env.py warp")
            return 1
        return subprocess.call([str(py), str(Path(__file__).resolve()), *raw])
    sys.path[:0] = [str(DEPLOY), str(TRAINING)]
    {"train": cmd_train, "export": cmd_export}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

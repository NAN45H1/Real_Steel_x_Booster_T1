"""Fine-tune a follow-me policy on the 27-joint model (mj_env27.py): Lindy's custom wrists move, the policy balances.

    python training/lindy_finetune27.py check training/policies/general --motion clip.npz          # wrists moving
    python training/lindy_finetune27.py check training/policies/general --motion clip.npz --still  # wrists at 0
    python training/lindy_finetune27.py train general27 --start training/policies/general --motion training/motions/lafan1
    python training/lindy_finetune27.py train general27 --motion training/motions/lafan1           # continue
    python training/lindy_finetune27.py export general27                                           # -> training/policies/general27/

The policy keeps today's shape (124 inputs, 23 actions), so lindy_live, lindy_live_run and lindy_sim2sim run it
as they run it133,750. The wrists are driven straight from their target (mj_env27.py's docstring says why).

`train --start <policy folder>` begins from an exported policy.pt: its actor and input normaliser are copied
exactly; the critic is new, so the first --critic-warmup iterations fit only the critic. Then PPO polishes with
small steps (lindy_gpu_train.py's polish settings: --desired-kl 0.004, --max-lr 1e-4, no entropy bonus).

PPO is lindy_gpu_train.py's (same network, normaliser, settings, checkpoint format), here on the CPU over
in-process envs. CPU batches are small (envs x 24 steps): good for setting up and checking, not for a real
fine-tune. Smoke test 2026-12-09: with 8 envs, PPO updates wore it133,750 down within a few hundred iterations,
so run the real fine-tune on the GPU (needs a 27-joint mjw_env; not written yet) or with many more envs.
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO / "training"
sys.path[:0] = [str(REPO / "external" / "booster_deploy"), str(TRAINING)]

import lindy_gpu_train as gpu  # noqa: E402  (PPO settings, network, checkpoint format, export)

RUNS = TRAINING / "logs" / "mj27"
POLICIES = TRAINING / "policies"
CHECKPOINT_EVERY = 50   # iterations


def from_policy(torch, policy_dir):
    """lindy_gpu_train's ActorCritic with an exported policy.pt's actor and normaliser (critic new)."""
    from mj_env27 import OBS_SIZE
    old = torch.jit.load(str(Path(policy_dir) / "policy.pt"), map_location="cpu")
    sd = {k: v.detach().clone() for k, v in old.state_dict().items()}
    if sd["net.0.weight"].shape[1] != OBS_SIZE or sd["net.6.weight"].shape[0] != 23:
        raise SystemExit("%s is not a 124-input, 23-output follow-me policy" % policy_dir)
    ac = gpu.build(torch)(OBS_SIZE, 23)
    with torch.no_grad():
        ac.actor.load_state_dict({k[len("net."):]: v for k, v in sd.items() if k.startswith("net.")})
        for norm in (ac.obs_norm, ac.critic_norm):
            norm.mean[:] = sd["mean"]
            norm.var[:] = sd["std"] ** 2 - 1e-8
            norm.count.fill_(1e6)   # the trained statistics hold; new data moves them slowly
    x = torch.randn(64, OBS_SIZE) * 2
    with torch.no_grad():
        diff = float((ac.actor(ac.obs_norm(x)) - old(x)).abs().max())
    if diff > 1e-4:
        raise SystemExit("copied policy differs from %s by %.2g" % (policy_dir, diff))
    return ac


def load(torch, name_or_dir):
    """An exported policy folder, or the newest checkpoint of run <name>. -> (ActorCritic, checkpoint or None)."""
    from mj_env27 import OBS_SIZE
    if (Path(name_or_dir) / "policy.pt").exists():
        return from_policy(torch, name_or_dir), None
    s = torch.load(gpu.latest_checkpoint(RUNS / name_or_dir), map_location="cpu")
    ac = gpu.build(torch)(OBS_SIZE, 23)
    ac.load_state_dict(s["model"])
    return ac, s


def cmd_check(args):
    """Play one motion with the policy's mean action, no randomisation, the wrists on random smooth targets
    (or at 0 with --still). Prints how long it stayed up and how closely the joints followed."""
    import numpy as np
    import torch
    import mj_env27
    ac, _ = load(torch, args.policy)
    env = mj_env27.TrackingEnv27(Path(args.motion), train=False)
    obs, _ = env.reset(seed=args.seed)
    env.wrist_moving = not args.still
    joint_err, wrist_err, fell = [], [], False
    with torch.no_grad():
        while True:
            a = ac.actor(ac.obs_norm(torch.tensor(obs)[None]))[0].numpy()
            obs, _, fell, trunc, info = env.step(a)
            joint_err.append(info["errors"]["joint_pos"])
            wrist_err.append(info["errors"]["wrist_pos"])
            if fell or trunc:
                break
            env._advance_wrist_cmd()
    print("%s on %s, wrists %s: %s after %.1f of %.1f s; joint error %.3f rad, wrists off target %.3f rad (RMS)"
          % (args.policy, Path(args.motion).name, "still" if args.still else "moving",
             "FELL" if fell else "stayed up", env.steps * mj_env27.POLICY_DT,
             (env.motion.frames - 1) * mj_env27.POLICY_DT, float(np.sqrt(np.mean(joint_err))),
             float(np.sqrt(np.mean(wrist_err)))))
    return 1 if fell else 0


def cmd_train(args):  # noqa: C901 (one PPO loop, as lindy_gpu_train.cmd_train)
    import numpy as np
    import torch
    import mj_env27

    torch.set_num_threads(max(1, args.threads))
    run = RUNS / args.name
    run.mkdir(parents=True, exist_ok=True)
    if args.start:
        if list(run.glob("model_*.pt")):
            raise SystemExit("%s already has checkpoints; leave out --start to continue it" % run)
        ac, s = from_policy(torch, args.start), None
        it, env_steps, lr = 0, 0, args.max_lr
        with torch.no_grad():
            ac.log_std.fill_(float(np.log(args.std)))
        print("Starting from %s" % args.start)
    else:
        ac, s = load(torch, args.name)
        it, env_steps, lr = s["iteration"], s["env_steps"], s["lr"]
        print("Continuing %s from iteration %d" % (run, it))
    opt = torch.optim.Adam(ac.parameters(), lr=lr)
    if s is not None:
        opt.load_state_dict(s["optimizer"])
    warmup_until = it + args.critic_warmup if args.start else it

    envs = [mj_env27.TrackingEnv27(Path(args.motion), train=True) for _ in range(args.envs)]
    obs = torch.tensor(np.stack([e.reset(seed=args.seed + k)[0] for k, e in enumerate(envs)]))
    n, T = args.envs, gpu.STEPS_PER_ENV
    ep_ret, ep_len, done_ret, done_len, falls = np.zeros(n), np.zeros(n), [], [], 0
    stop_at = it + args.iterations
    try:
        while it < stop_at:
            t0 = time.time()
            buf = {k: [] for k in ("obs", "act", "logp", "val", "rew", "done", "timeout_val")}
            with torch.no_grad():
                for _ in range(T):
                    ac.obs_norm.update(obs)
                    ac.critic_norm.update(obs)
                    d = ac.dist(obs)
                    a = d.sample()
                    buf["obs"].append(obs)
                    buf["act"].append(a)
                    buf["logp"].append(d.log_prob(a).sum(-1))
                    buf["val"].append(ac.value(obs))
                    nxt, rew, done, tval = [], np.zeros(n), np.zeros(n), np.zeros(n)
                    for k, e in enumerate(envs):
                        o, r, fell, trunc, _ = e.step(a[k].numpy())
                        rew[k] = r
                        ep_ret[k] += r
                        ep_len[k] += 1
                        if fell or trunc:
                            if trunc:   # bootstrap a time-out from the state it stopped in
                                tval[k] = float(ac.value(torch.tensor(o)[None]))
                            falls += int(fell)
                            done_ret.append(ep_ret[k])
                            done_len.append(ep_len[k])
                            ep_ret[k] = ep_len[k] = 0
                            done[k] = 1
                            o, _ = e.reset()
                        nxt.append(o)
                    buf["rew"].append(torch.tensor(rew, dtype=torch.float32))
                    buf["done"].append(torch.tensor(done, dtype=torch.float32))
                    buf["timeout_val"].append(torch.tensor(tval, dtype=torch.float32))
                    obs = torch.tensor(np.stack(nxt))
                last_val = ac.value(obs)
            b = {k: torch.stack(v) for k, v in buf.items()}
            rew = b["rew"] + gpu.GAMMA * b["timeout_val"]
            adv = torch.zeros(T, n)
            gae = torch.zeros(n)
            for t in reversed(range(T)):
                nv = last_val if t == T - 1 else b["val"][t + 1]
                delta = rew[t] + gpu.GAMMA * nv * (1 - b["done"][t]) - b["val"][t]
                gae = delta + gpu.GAMMA * gpu.LAM * (1 - b["done"][t]) * gae
                adv[t] = gae
            flat = {"obs": b["obs"].reshape(T * n, -1), "act": b["act"].reshape(T * n, -1),
                    "logp": b["logp"].reshape(-1), "val": b["val"].reshape(-1), "ret": (adv + b["val"]).reshape(-1)}
            a_all = adv.reshape(-1)
            flat["adv"] = (a_all - a_all.mean()) / (a_all.std() + 1e-8)
            warm = it < warmup_until
            batch = T * n // gpu.MINIBATCHES
            for _ in range(gpu.EPOCHS):
                perm = torch.randperm(T * n)
                for m in range(gpu.MINIBATCHES):
                    idx = perm[m * batch:(m + 1) * batch]
                    o = flat["obs"][idx]
                    v = ac.value(o)
                    v_clip = flat["val"][idx] + torch.clamp(v - flat["val"][idx], -gpu.CLIP, gpu.CLIP)
                    vloss = torch.max((v - flat["ret"][idx]) ** 2, (v_clip - flat["ret"][idx]) ** 2).mean()
                    loss = gpu.VALUE_COEF * vloss
                    if not warm:
                        d = ac.dist(o)
                        ratio = torch.exp(d.log_prob(flat["act"][idx]).sum(-1) - flat["logp"][idx])
                        a_ = flat["adv"][idx]
                        pg = -torch.min(ratio * a_, torch.clamp(ratio, 1 - gpu.CLIP, 1 + gpu.CLIP) * a_).mean()
                        loss = loss + pg - args.entropy * d.entropy().sum(-1).mean()
                        old_mu, old_std = d.mean.detach(), d.stddev.detach()
                    opt.zero_grad()
                    loss.backward()
                    if warm:
                        for p in list(ac.actor.parameters()) + [ac.log_std]:
                            p.grad = None
                    torch.nn.utils.clip_grad_norm_(ac.parameters(), gpu.MAX_GRAD_NORM)
                    opt.step()
                    if not warm:   # lindy_gpu_train's adaptive learning rate, on the KL this step made
                        with torch.no_grad():
                            nd = ac.dist(o)
                            kl = torch.sum(torch.log(nd.stddev / old_std) + (old_std ** 2 + (old_mu - nd.mean) ** 2)
                                           / (2.0 * nd.stddev ** 2) - 0.5, -1).mean()
                        if kl > args.desired_kl * 2.0:
                            lr = max(1e-5, lr / 1.5)
                        elif 0.0 < kl < args.desired_kl / 2.0:
                            lr = min(args.max_lr, lr * 1.5)
                        for g in opt.param_groups:
                            g["lr"] = lr
            it += 1
            env_steps += T * n
            mean_ret = float(np.mean(done_ret[-50:])) if done_ret else float("nan")
            mean_len = float(np.mean(done_len[-50:])) if done_len else float("nan")
            print("it %d%s  return %.2f  length %.0f  falls %d  value loss %.3f  lr %.1e  %.1f s"
                  % (it, " (critic warm-up)" if warm else "", mean_ret, mean_len, falls, float(vloss), lr,
                     time.time() - t0), flush=True)
            if it % CHECKPOINT_EVERY == 0:
                save(run, ac, opt, it, env_steps, lr, args.start)
    except KeyboardInterrupt:
        print("Stopped.")
    print("Saved %s" % save(run, ac, opt, it, env_steps, lr, args.start))


def save(run, ac, opt, it, env_steps, lr, start):
    import torch
    path = run / ("model_%d.pt" % it)
    torch.save({"model": ac.state_dict(), "optimizer": opt.state_dict(), "iteration": it, "env_steps": env_steps,
                "lr": lr, "started_from": start}, path)
    return path


def cmd_export(args):
    import torch
    from mj_env27 import OBS_SIZE
    ac, s = load(torch, args.name)
    dest = POLICIES / args.name
    dest.mkdir(parents=True, exist_ok=True)
    gpu.torchscript_actor(torch, ac.eval(), OBS_SIZE).save(str(dest / "policy.pt"))
    info = {"model": "T1_23dof_lindy_arms.xml (27 joints, wrists driven directly)", "env": "mj_env27.py",
            "trained_in": "lindy_finetune27.py (CPU PPO)", "env_steps": int(s["env_steps"]),
            "iteration": int(s["iteration"]), "started_from": s.get("started_from"),
            "exported": datetime.datetime.now().isoformat(timespec="seconds")}
    (dest / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Policy ready: %s (iteration %d), same inputs and outputs as the 23-joint follow-me policies"
          % (dest, s["iteration"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="play one motion with the wrists moving (no randomisation)")
    c.add_argument("policy", help="an exported policy folder, or a run name")
    c.add_argument("--motion", required=True, help="one motion .npz")
    c.add_argument("--still", action="store_true", help="wrist targets held at 0")
    c.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train", help="PPO on the CPU")
    t.add_argument("name")
    t.add_argument("--start", help="exported policy folder to begin from (a new run)")
    t.add_argument("--motion", required=True, help="motion .npz or library folder (training/motions/...)")
    t.add_argument("--envs", type=int, default=8)
    t.add_argument("--iterations", type=int, default=1_000_000)
    t.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--critic-warmup", type=int, default=50, help="with --start: first iterations fit only the critic")
    t.add_argument("--std", type=float, default=0.2, help="with --start: action noise to explore with")
    t.add_argument("--desired-kl", type=float, default=0.004)
    t.add_argument("--max-lr", type=float, default=1e-4)
    t.add_argument("--entropy", type=float, default=0.0)
    e = sub.add_parser("export", help="newest checkpoint -> training/policies/<name>/policy.pt")
    e.add_argument("name")
    args = ap.parse_args(argv)
    sys.exit({"check": cmd_check, "train": cmd_train, "export": cmd_export}[args.cmd](args))


if __name__ == "__main__":
    main()

"""Lindy with the custom wrist + Inspire hand on both arms, wrists moving: GPU fine-tune and exams.

Run in the training checkout (the branch lindy_gpu_train.py --start-from, lindy_follow.py exam2 and live_safety.py
are on: claude/project-thread-ll7xkc and its children), with this repo's lindy_arm_model.py, mj_env27.py,
lindy_finetune27.py and Mike's wrist STLs in external/lindy_wrist/. Working files are not changed: like
lindy_stock.py, this swaps the model in and runs the usual scripts.

    python training/lindy_wrist_gpu.py run lindy_follow.py live training/policies/general takes/*.jsonl  # any script
    python training/lindy_wrist_gpu.py exam training/policies/general          # every exam -> score
    python training/lindy_wrist_gpu.py seed training/policies/general lafan1   # checkpoint from policy.pt (+ critic)
    python training/lindy_wrist_gpu.py train lafan1 --resume --start-from <seed> --steps 4e10 --desired-kl 0.004 ...
    python training/lindy_wrist_gpu.py watch lafan1 --best <original's score>  # exam checkpoints, keep the best

Models (lindy_arm_model.py):
  - exams and `run` use T1_23dof_lindy_arms23.xml: the real arm's geometry and weighed masses, wrists held at 0.
    So the usual exams (lindy_follow.py) run unchanged and compare fairly with the original policy.
  - training uses T1_23dof_lindy_arms.xml (27 joints) through WarpTrackingEnv27 below: the policy keeps its 124
    inputs and 23 actions; the wrists follow random smooth targets (mj_env27.py's), so it learns to balance and
    track while the hands swing. Checkpoints go to training/logs/mjw27/<run>/.
  - the exam adds `wrists`: every held-out piece with the wrists moving (lindy_finetune27.py check, 27 joints).

Score (lindy_stock_eval.py's, Mike's 3 : 2 balance : accuracy, max 2000):
    1200 * mean((live + hard) / 14, exam / 24, up / 23) + 800 * pass / 23
A checkpoint is kept only if its score beats the start's, and it stays up on at least as many held-out pieces
with the wrists moving.
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO / "training"
MOTIONS = TRAINING / "motions"
POLICIES = TRAINING / "policies"
RUNS = TRAINING / "logs" / "mjw27"
DEPLOY = REPO / "external" / "booster_deploy"
VENV = {"sim": REPO / "external" / "sim-venv", "warp": REPO / "external" / "warp-venv"}


def venv_python(kind):
    return VENV[kind] / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def in_venv(kind, argv):
    """Re-run this file with argv in that venv unless already in it. -> exit code, or None when already there."""
    py = venv_python(kind)
    if Path(sys.prefix).resolve() == VENV[kind].resolve():
        sys.path[:0] = [str(DEPLOY), str(TRAINING)]
        return None
    return subprocess.call([str(py), str(Path(__file__).resolve()), *argv])


def patch():
    """Point lindy_robot (so mj_env, mj_motion, lindy_follow, lindy_sim2sim) at the rigid-wrist arms model."""
    import lindy_arm_model
    import lindy_robot
    import mj_env27
    _, p23 = lindy_arm_model.write_models()
    lindy_robot.mjcf_path = lambda: p23
    lindy_robot.HAND_BODIES = ("left_inspire_hand", "right_inspire_hand")
    lindy_robot.HAND_MASS_SCALE = mj_env27.HAND_MASS_SCALE


# ---------------------------------------------------------------- the 27-joint GPU env

def warp_env_class():
    """mjw_env.WarpTrackingEnv on the 27-joint model (imported here: it needs the warp venv)."""
    import math
    import torch
    import mj_env
    import mj_env27
    import mjw_env
    from mjw_env import qapply, qconj, qeuler, qmul, rot6
    from mj_env import JOINT_POS_RANGE, OBS_NOISE, POLICY_DT, POSE_RANGE, DECIMATION

    class WarpTrackingEnv27(mjw_env.WarpTrackingEnv):
        """23 joints for the policy (Booster's, as in mjw_env), 4 wrists driven to their own random targets."""

        def __init__(self, *args, **kw):
            real = mj_env.TrackingEnv
            mj_env.TrackingEnv = mj_env27.TrackingEnv27   # mjw_env takes its model and index maps from this
            try:
                super().__init__(*args, **kw)
            finally:
                mj_env.TrackingEnv = real
            ref, dev = self.ref, self.dev
            L = lambda x: torch.as_tensor(x, dtype=torch.long, device=dev)  # noqa: E731
            F = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)  # noqa: E731
            self.q23, self.v23, self.qw, self.vw = L(ref.q23), L(ref.v23), L(ref.qw), L(ref.vw)
            self.w_lo, self.w_hi = F(ref.wrist_lo), F(ref.wrist_hi)
            self.w_soft_lo, self.w_soft_hi = F(ref.wrist_soft_lo), F(ref.wrist_soft_hi)
            self.w_effort = F(ref.wrist_effort)
            n = self.n
            self.w_cmd, self.w_goal = torch.zeros(n, 4, device=dev), torch.zeros(n, 4, device=dev)
            self.w_until = torch.zeros(n, dtype=torch.long, device=dev)
            self.w_moving = torch.zeros(n, dtype=torch.bool, device=dev)

        def reset(self, ids=None):
            if ids is None:
                ids = torch.arange(self.n, device=self.dev)
            k = len(ids)
            if k == 0:
                return
            import warp as wp
            import mujoco_warp as mjw
            mask = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            mask[ids] = True
            mjw.reset_data(self.m, self.d, reset=wp.from_torch(mask))
            c, t = self._start(k)
            self.clip[ids], self.t[ids] = c, t
            self.cmd_lag[ids] = torch.randint(mj_env.CMD_LAG_FRAMES[0], mj_env.CMD_LAG_FRAMES[1] + 1, (k,),
                                              generator=self.gen, device=self.dev)
            f = self.clip_start[c] + t
            a = self.anchor_motion
            root_pos, root_q = self.m_body_pos[f, a].clone(), self.m_body_quat[f, a].clone()
            lin, ang = self.m_body_lin[f, a].clone(), self.m_body_ang[f, a].clone()
            joints = self.m_joint_pos[f].clone()
            if self.train:
                r = torch.as_tensor(POSE_RANGE, device=self.dev, dtype=torch.float32)
                nz = self._u(-r, r, (k, 6))
                root_pos += nz[:, :3]
                root_q = qmul(qeuler(nz[:, 3], nz[:, 4], nz[:, 5]), root_q)
                v = self._u(self.lo_vel, self.hi_vel, (k, 6))
                lin, ang = lin + v[:, :3], ang + v[:, 3:]
                joints += self._u(-JOINT_POS_RANGE, JOINT_POS_RANGE, (k, 23))
                self._randomize(ids, k)
            else:
                self.delay[ids] = 0
                self.next_push[ids] = math.inf
            joints_mj = torch.clamp(joints[:, self.mj2sim], self.hard_lo, self.hard_hi)
            rows = ids[:, None]
            self.qpos[ids, :3], self.qpos[ids, 3:7] = root_pos, root_q
            self.qpos[rows, self.q23] = joints_mj
            self.qpos[rows, self.qw] = 0.0
            self.qvel[ids, :3], self.qvel[ids, 3:6] = lin, qapply(qconj(root_q), ang)
            self.qvel[rows, self.v23] = self.m_joint_vel[f][:, self.mj2sim]
            self.qvel[rows, self.vw] = 0.0
            self.warm[ids] = 0.0
            self.last_action[ids] = 0.0
            self.prev_action[ids] = 0.0
            self.targets[ids] = joints_mj.unsqueeze(1)
            self.steps[ids] = 0
            self.w_cmd[ids], self.w_goal[ids], self.w_until[ids] = 0.0, 0.0, 0
            self.w_moving[ids] = self.train & (torch.rand(k, generator=self.gen, device=self.dev) > mj_env27.WRIST_STILL)

        def observe(self, target_joint_pos, target_joint_vel, target_trunk_quat, noise):
            q, qd = self.qpos, self.qvel
            parts = [rot6(qmul(qconj(q[:, 3:7]), target_trunk_quat)), qd[:, 3:6],
                     q[:, self.q23][:, self.sim2mj] - self.default_sim, qd[:, self.v23][:, self.sim2mj]]
            if noise:
                parts = [p + self._u(-n, n, p.shape) for p, n in
                         zip(parts, (OBS_NOISE["ori"], OBS_NOISE["ang_vel"], OBS_NOISE["joint_pos"],
                                     OBS_NOISE["joint_vel"]))]
                target_joint_pos = target_joint_pos + self._u(-1, 1, target_joint_pos.shape) * mj_env.CMD_NOISE["joint_pos"]
                target_joint_vel = target_joint_vel + self._u(-1, 1, target_joint_vel.shape) * mj_env.CMD_NOISE["joint_vel"]
            return torch.cat([target_joint_pos, target_joint_vel, *parts, self.last_action], -1)

        def rewards(self):
            # the parent's, with the 23 joints read through q23 (it reads qpos[:, 7:] for joint_pos/joint_limit)
            saved = self.qpos
            self.qpos = torch.cat([saved[:, :7], saved[:, self.q23]], 1)
            try:
                return super().rewards()
            finally:
                self.qpos = saved

        def act(self, action):
            target = (self.default_sim + action * self.action_scale_sim)[:, self.mj2sim]
            prev = self.targets[:, -1]
            target = torch.minimum(torch.maximum(target, prev - self.live_step), prev + self.live_step)
            target = torch.minimum(torch.maximum(target, self.live_lo), self.live_hi)
            self.targets = torch.cat([self.targets[:, 1:], target.unsqueeze(1)], 1)
            ar = torch.arange(self.n, device=self.dev)
            for k in range(DECIMATION):
                ago = torch.clamp((self.delay - k + DECIMATION - 1) // DECIMATION, 0, 2)
                tgt = self.targets[ar, 2 - ago]
                q, qd = self.qpos[:, self.q23], self.qvel[:, self.v23]
                body = torch.clamp(self.kp * (tgt - q) - self.kd * qd, -self.effort, self.effort)
                w, wd = self.qpos[:, self.qw], self.qvel[:, self.vw]
                wrist = torch.clamp(mj_env27.WRIST_KP * (self.w_cmd - w) - mj_env27.WRIST_KD * wd,
                                    -self.w_effort, self.w_effort)
                self.ctrl.copy_(torch.cat([body, wrist], 1))   # actuators: Booster's 23, then the wrists
                self._physics_step()
            self.steps += 1
            self.prev_action, self.last_action = self.last_action, action.clone()

        def step(self, action):
            out = super().step(action)
            if self.train:   # mj_env27's random wrist targets: a new goal every 0.5-2 s, low-pass toward it
                due = self.steps >= self.w_until
                if bool(due.any()):
                    ids = due.nonzero().squeeze(1)
                    g = self._u(self.w_soft_lo, self.w_soft_hi, (len(ids), 4))
                    self.w_goal[ids] = g * self.w_moving[ids, None].float()
                    lo, hi = mj_env27.WRIST_HOLD_SECONDS
                    self.w_until[ids] = self.steps[ids] + (self._u(lo, hi, (len(ids),)) / POLICY_DT).long()
                self.w_cmd += (self.w_goal - self.w_cmd) * (POLICY_DT / mj_env27.WRIST_TAU)
            return out

    return WarpTrackingEnv27


# ---------------------------------------------------------------- commands

def cmd_run(argv):
    """Any training script with the arms model swapped in."""
    script = Path(argv[0]) if Path(argv[0]).is_file() else TRAINING / argv[0]
    code = in_venv("warp" if script.name == "lindy_gpu_train.py" else "sim", ["run", *argv])
    if code is not None:
        return code
    patch()
    sys.argv = [str(script), *argv[1:]]
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0


def cmd_train(argv):
    """lindy_gpu_train.py train/export, unchanged, on WarpTrackingEnv27, checkpoints in training/logs/mjw27/."""
    code = in_venv("warp", ["train", *argv])
    if code is not None:
        return code
    patch()
    import lindy_gpu_train as G
    shim = types.ModuleType("mjw_env")          # lindy_gpu_train does `import mjw_env` inside cmd_train
    shim.WarpTrackingEnv = warp_env_class()
    sys.modules["mjw_env"] = shim
    G.RUNS = RUNS
    G.POLICIES = POLICIES / "wrist27"
    return G.main(["train", *argv]) or 0


def cmd_seed(argv):
    """A checkpoint from an exported policy.pt: its actor and normaliser, and a critic fitted with the actor frozen
    (as lindy_stock.py seed, on WarpTrackingEnv27)."""
    ap = argparse.ArgumentParser(prog="lindy_wrist_gpu.py seed")
    ap.add_argument("policy")
    ap.add_argument("run")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--std", type=float, default=0.3)
    args = ap.parse_args(argv)
    code = in_venv("warp", ["seed", *argv])
    if code is not None:
        return code
    patch()
    import math
    import torch
    import lindy_gpu_train as G
    from mj_env import OBS_SIZE
    info = json.loads((Path(args.policy) / "info.json").read_text())
    sd = torch.jit.load(str(Path(args.policy) / "policy.pt"), map_location="cpu").state_dict()
    env = warp_env_class()(G.motion_file(args.run), args.envs, seed=1)
    dev = env.dev
    ac = G.build(torch)(OBS_SIZE, 23).to(dev)
    with torch.no_grad():
        for i in (0, 2, 4, 6):
            ac.actor[i].weight.copy_(sd["net.%d.weight" % i])
            ac.actor[i].bias.copy_(sd["net.%d.bias" % i])
        for norm in (ac.obs_norm, ac.critic_norm):
            norm.mean.copy_(sd["mean"])
            norm.var.copy_((sd["std"] ** 2 - 1e-8).clamp(min=1e-8))
            norm.count.fill_(1e8)
        ac.log_std.fill_(math.log(args.std))
    opt_c = torch.optim.Adam(list(ac.critic.parameters()), lr=1e-3)
    n, T = args.envs, G.STEPS_PER_ENV
    env.reset()
    obs, critic = env.obs()
    print("Fitting a critic to %s for %d iterations (actor frozen)" % (args.policy, args.warmup), flush=True)
    t0 = time.time()
    for it in range(1, args.warmup + 1):
        b_crit = torch.zeros((T, n, OBS_SIZE), device=dev)
        b_val, b_rew, b_done = (torch.zeros((T, n), device=dev) for _ in range(3))
        with torch.no_grad():
            for k in range(T):
                ac.critic_norm.update(critic)
                a = ac.dist(obs).sample()
                b_crit[k], b_val[k] = critic, ac.value(critic)
                obs, critic, r, fell, timed_out, _ = env.step(a)
                b_rew[k] = r + G.GAMMA * ac.value(env.final_critic) * timed_out.float()
                b_done[k] = (fell | timed_out).float()
            last = ac.value(critic)
            gae, ret = torch.zeros(n, device=dev), torch.zeros((T, n), device=dev)
            for k in reversed(range(T)):
                nxt = last if k == T - 1 else b_val[k + 1]
                nt = 1.0 - b_done[k]
                gae = b_rew[k] + G.GAMMA * nxt * nt - b_val[k] + G.GAMMA * G.LAM * nt * gae
                ret[k] = gae + b_val[k]
        fc, fr = b_crit.reshape(-1, OBS_SIZE), ret.reshape(-1)
        mb = fc.shape[0] // G.MINIBATCHES
        vl = 0.0
        for _ in range(G.EPOCHS):
            perm = torch.randperm(fc.shape[0], device=dev)
            for j in range(G.MINIBATCHES):
                idx = perm[j * mb:(j + 1) * mb]
                loss = ((ac.value(fc[idx]) - fr[idx]) ** 2).mean()
                opt_c.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.critic.parameters(), G.MAX_GRAD_NORM)
                opt_c.step()
                vl += float(loss) / (G.EPOCHS * G.MINIBATCHES)
        if it % 10 == 0 or it == 1:
            print("warmup %4d  value loss %.4f  fell %.4f  (%.0f s)" % (it, vl, float(b_done.mean()), time.time() - t0),
                  flush=True)
    run = RUNS / args.run
    run.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.Adam(ac.parameters(), lr=1e-4)
    path = G.save(run, ac, opt, int(info.get("iteration", 0)), int(info.get("env_steps", 0)), 1e-4, env.bin_failed)
    print("Seed checkpoint: %s" % path)
    return 0


def follow(*args, timeout=3600):
    p = subprocess.run([str(venv_python("sim")), str(Path(__file__).resolve()), "run", "lindy_follow.py",
                        *map(str, args)], capture_output=True, text=True, timeout=timeout, cwd=str(REPO))
    return p.stdout + p.stderr


def wrists_check(policy, clip):
    p = subprocess.run([str(venv_python("sim")), str(TRAINING / "lindy_finetune27.py"), "check", str(policy),
                        "--motion", str(clip)], capture_output=True, text=True, timeout=1800, cwd=str(REPO),
                       env={**os.environ, "PYTHONPATH": os.pathsep.join([str(DEPLOY), str(TRAINING)])})
    return p.stdout + p.stderr


def exam(policy, workers=4):
    """Every exam on one policy (lindy_stock_eval.py's, on the arms model) plus the moving-wrist one."""
    takes = sorted((MOTIONS / "takes").glob("*.jsonl"))
    held = sorted((MOTIONS / "lafan1_heldout").glob("*.npz"))
    with cf.ThreadPoolExecutor(workers) as pool:
        f_live = pool.submit(follow, "live", policy, *takes)
        f_hard = pool.submit(follow, "live", policy, *takes, "--hard")
        f_exam = pool.submit(follow, "exam2", policy, *held, "--level", "2")
        f_motion = [(h.stem, pool.submit(follow, "motion", policy, h)) for h in held]
        f_wrist = [(h.stem, pool.submit(wrists_check, policy, h)) for h in held]
        live_out, hard_out, exam_out = f_live.result(), f_hard.result(), f_exam.result()
        motion_out = [(n, f.result()) for n, f in f_motion]
        wrist_out = [(n, f.result()) for n, f in f_wrist]

    def num(rx, text, default=0):
        m = re.search(rx, text)
        return int(m.group(1)) if m else default

    r = {"live": num(r"Live exam: (\d+) of", live_out), "hard": num(r"Hard live exam: (\d+) of", hard_out),
         "exam": num(r"Exam level \d+: (\d+) of", exam_out), "exam_n": num(r"Exam level \d+: \d+ of (\d+)", exam_out, 24),
         "n": len(motion_out), "up": sum("fell at" not in o for _, o in motion_out),
         "pass": sum("Result : PASS" in o for _, o in motion_out),
         "wrists_up": sum("stayed up" in o for _, o in wrist_out)}
    r["score"] = round(1200 * ((r["live"] + r["hard"]) / 14 + r["exam"] / max(1, r["exam_n"]) + r["up"] / max(1, r["n"]))
                       / 3 + 800 * r["pass"] / max(1, r["n"]), 1)
    head = ("live %d of 7, hard %d of 7, exam level 2 %d of %d, up %d of %d, PASS %d of %d, wrists moving: up %d of %d,"
            " score %.0f" % (r["live"], r["hard"], r["exam"], r["exam_n"], r["up"], r["n"], r["pass"], r["n"],
                             r["wrists_up"], r["n"], r["score"]))
    lines = ["   live %s" % l.strip() for l in live_out.splitlines() if re.search("PASS|FAIL", l)]
    lines += ["   hard %s" % l.strip() for l in hard_out.splitlines() if re.search("PASS|FAIL", l)]
    lines += ["   exam2 %s" % l.strip() for l in exam_out.splitlines() if re.search("PASS|FAIL", l) and not l.startswith("Exam")]
    lines += ["   held-out %s: %s" % (n, " | ".join(l.strip() for l in o.splitlines() if re.match(r"^(Result|Joints)", l)))
              for n, o in motion_out]
    lines += ["   wrists %s" % o.strip().splitlines()[-1] if o.strip() else "   wrists %s: no output" % n
              for n, o in wrist_out]
    if not (r["live"] or r["hard"] or r["exam"] or r["up"]):
        lines.append("   OUTPUT: %s" % (live_out + exam_out)[-1500:])
    return r, head, lines


def cmd_exam(argv):
    ap = argparse.ArgumentParser(prog="lindy_wrist_gpu.py exam")
    ap.add_argument("policy")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    t0 = time.time()
    r, head, lines = exam(args.policy, args.workers)
    print("%s: %s  (%.0f min)\n%s" % (args.policy, head, (time.time() - t0) / 60, "\n".join(lines)))
    (Path(args.policy) / "wrist27_exam.json").write_text(json.dumps(r, indent=2) + "\n")
    return 0


def export(ckpt, dest):
    sys.path[:0] = [str(DEPLOY), str(TRAINING)]
    import torch
    import lindy_gpu_train as G
    from mj_env import OBS_SIZE
    s = torch.load(ckpt, map_location="cpu")
    ac = G.build(torch)(OBS_SIZE, 23)
    ac.load_state_dict(s["model"])
    dest.mkdir(parents=True, exist_ok=True)
    G.torchscript_actor(torch, ac.eval(), OBS_SIZE).save(str(dest / "policy.pt"))
    info = {"motion": "lafan1", "arms": "custom wrist + Inspire hand on both arms, wrists moving (lindy_wrist_gpu.py)",
            "trained_in": "MuJoCo Warp on the GPU (WarpTrackingEnv27, lindy_gpu_train.py PPO)",
            "env_steps": int(s["env_steps"]), "iteration": int(s["iteration"]),
            "checkpoint": "training/logs/mjw27/%s/%s" % (Path(ckpt).parent.name, Path(ckpt).name),
            "exported": datetime.datetime.now().isoformat(timespec="seconds")}
    (dest / "info.json").write_text(json.dumps(info, indent=2) + "\n")


def cmd_watch(argv):
    """Exam each new checkpoint of a run; keep the best at training/policies/wrist27 only if it beats --best."""
    ap = argparse.ArgumentParser(prog="lindy_wrist_gpu.py watch")
    ap.add_argument("run")
    ap.add_argument("--best", type=float, required=True, help="the starting policy's score (exam)")
    ap.add_argument("--wrists-up", type=int, required=True, help="the starting policy's wrists-moving up count")
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    code = in_venv("sim", ["watch", *argv])
    if code is not None:
        return code
    folder, log = RUNS / args.run, RUNS / ("%s_eval.log" % args.run)
    keep, cand = POLICIES / "wrist27", POLICIES / "wrist27_candidate"
    state = RUNS / ("%s_eval_state.json" % args.run)
    st = json.loads(state.read_text()) if state.exists() else {"checked": 0, "best": args.best}
    print("Watching %s (to beat: score %.0f, wrists up %d)" % (folder, st["best"], args.wrists_up), flush=True)
    while True:
        its = sorted(int(p.stem.split("_")[1]) for p in folder.glob("model_*.pt"))
        new = [i for i in its[1:] if i > st["checked"] and (i - its[0]) % args.every == 0]
        if not new:
            time.sleep(60)
            continue
        it = new[-1]
        st["checked"] = it
        export(folder / ("model_%d.pt" % it), cand)
        t0 = time.time()
        r, head, lines = exam(cand, args.workers)
        with open(log, "a", encoding="utf-8") as f:
            f.write("%s  iteration %d (%.0f min): %s\n%s\n" % (datetime.datetime.now().isoformat(timespec="seconds"),
                                                              it, (time.time() - t0) / 60, head, "\n".join(lines)))
        if r["score"] > st["best"] and r["wrists_up"] >= args.wrists_up:
            st["best"] = r["score"]
            keep.mkdir(parents=True, exist_ok=True)
            for name in ("policy.pt", "info.json"):
                shutil.copyfile(cand / name, keep / name)
            (keep / "heldout.txt").write_text("iteration %d: %s\n%s\n" % (it, head, "\n".join(lines)), encoding="utf-8")
            with open(log, "a", encoding="utf-8") as f:
                f.write("   NEW BEST %.0f -> %s\n" % (r["score"], keep))
        state.write_text(json.dumps(st))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = {"run": cmd_run, "train": cmd_train, "seed": cmd_seed, "exam": cmd_exam, "watch": cmd_watch}
    if not argv or argv[0] not in cmds:
        print(__doc__)
        return 1
    return cmds[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main())

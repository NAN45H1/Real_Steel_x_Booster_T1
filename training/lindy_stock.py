"""Follow-me for Lindy's arms as they are now: STOCK forearms, or one custom wrist + Inspire hand (left) and one stock.

lindy_robot.py models the planned robot (custom wrist + hand on both arms, 1.30 / 1.58 kg). Until both are built the
real Lindy runs with stock lower forearms (the 2026-12-06 boxing run), or the left custom and the right stock. This
file trains and checks a policy for those, without touching the working files: it swaps lindy_robot's model for one
of the ARMS below and then runs the usual script (lindy_gpu_train.py, lindy_follow.py, ...) unchanged.

    python training/lindy_stock.py ARMS SCRIPT [args...]
    python training/lindy_stock.py train lindy_gpu_train.py train stock --resume --start-from ...
    python training/lindy_stock.py stock lindy_follow.py live training/policies/stock takes/*.jsonl
    python training/lindy_stock.py left  lindy_follow.py live training/policies/stock takes/*.jsonl --hard
    python training/lindy_stock.py seed training/policies/general stock   # checkpoint from a policy.pt (below)
    python training/lindy_stock.py info                                    # masses of every ARMS model

ARMS (per side: "stock" = Booster's lower forearm and hand ball, "custom" = lindy_robot.py's wrist + hand,
"payload" = stock forearm plus an extra mass at the wrist that training randomises):
    stock   both stock                                      (the 2026-12-06 boxing run)
    left    left custom 1.30 kg, right stock                (Mike 2026-12-05: only the left is built)
    both    both custom (= lindy_robot.py)                  (the plan)
    train   both payload: 0 to 1.30 kg extra at each wrist, independently, so one policy covers all three

Results (2026-12-09, lindy_stock_eval.py): general it133750 scores 1862 on stock, 1736 on left, 1834 on both, so it
already runs on stock arms. A fine-tune from it on ARMS train (seed below, --desired-kl 0.006 --max-lr 3e-4 --entropy 0,
3000 iterations) only got worse (worst setup 1162-1425), so it was dropped. When resuming from it133750, pass
--steps above 29e9 (its env steps), or lindy_gpu_train stops at once.

`seed` makes a checkpoint from an exported policy.pt (its actor and observation normaliser; a new critic, fitted
with the actor frozen before PPO may change the actor), for fine-tuning when the full checkpoint isn't on this PC.
"""
import os
import runpy
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO / "training"
sys.path.insert(0, str(TRAINING))
import lindy_robot  # noqa: E402

PAYLOAD = {"mass": 1.0, "com": 0.22,   # kg, m from the elbow yaw joint: the custom wrist + hand's centre of mass
           "scale": (0.0, 1.3)}        # training mass = PAYLOAD mass * U(scale): 0 (stock) .. 1.3 kg (custom + cables)
ARMS = {
    "stock": {"left": "stock", "right": "stock"},
    "left": {"left": "custom", "right": "stock"},
    "both": {"left": "custom", "right": "custom"},
    "train": {"left": "payload", "right": "payload"},
    "bias": {"left": "payload", "right": "payload"},   # = train, but the wrist masses sampled as BIAS below
    "bias_cap": {"left": "payload", "right": "payload"},   # = bias, and failing moments practised at most 1 + SAMPLE_CAP times
}
# ARMS bias (2026-12-09, after "train" plateaued with "both" always the weakest setup): each world draws one setup,
# mostly the heavy one, and gets the extra kg the custom wrist + hand adds over the stock forearm, +-jitter.
BIAS = {"extra": {"both": (0.98, 1.26), "left": (0.98, 0.0), "stock": (0.0, 0.0)},   # kg (left, right)
        "share": {"both": 0.5, "left": 0.25, "stock": 0.25}, "jitter": 0.15,
        "held": (0.0, 1.0)}   # kg, an object held in each hand on top: U(held), independently per side
# held (2026-12-10, HAND_WRIST_PLAN.md study with it133750): objects cost balance from ~1 kg per hand, 0.5 kg is free
# ARMS bias_cap (2026-12-14): under bias, 99% of the practice went to failing seconds, about 35 of 686 clips at any time,
# while exam scores wandered: skills outside the current few were not practised. Same cap as the CORE4D pipeline.
SAMPLE_CAP = 10.0
STOCK_FOREARM_SCALE = (0.8, 1.2)   # stock forearm mass uncertainty in the hard exam (cables, tape, the strap)


def hand_body(side, kind):
    """The body whose mass the training and the hard exam randomise on that side."""
    return {"stock": side + "_elbow_yaw_link", "custom": side + "_inspire_hand", "payload": side + "_payload"}[kind]


def build_xml(arms):
    import mujoco
    spec = mujoco.MjSpec.from_file(str(lindy_robot.STOCK))
    h = lindy_robot.HANDS
    for side, kind in ARMS[arms].items():
        sign = 1.0 if side == "left" else -1.0
        forearm = spec.body(side + "_elbow_yaw_link")
        if kind == "custom":   # exactly lindy_robot.build_xml's hand, on this side only
            for g in list(forearm.geoms):
                spec.delete(g)
            forearm.mass, forearm.inertia, forearm.explicitinertial = 0.01, [1e-6, 1e-6, 1e-6], True
            hand = forearm.add_body(name=side + "_inspire_hand", pos=[0.0, sign * h["mount"], 0.0])
            mass = h["mass"][side]
            hand.mass, hand.ipos = mass, [0.0, sign * h["com"], 0.0]
            a, b, c = h["thickness"], h["length"], h["width"]
            hand.inertia = [mass / 12 * (b * b + c * c), mass / 12 * (a * a + c * c), mass / 12 * (a * a + b * b)]
            hand.explicitinertial = True
            hand.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[a / 2, b / 2, c / 2], pos=[0.0, sign * b / 2, 0.0],
                          contype=1, conaffinity=1, density=0, rgba=[0.85, 0.85, 0.85, 1.0])
            spec.add_exclude(bodyname1=side + "_elbow_pitch_link", bodyname2=side + "_inspire_hand")
        elif kind == "payload":   # stock forearm kept; a point-ish mass where the custom hand's centre of mass is
            m = PAYLOAD["mass"]
            p = forearm.add_body(name=side + "_payload", pos=[0.0, 0.0, 0.0])
            p.mass, p.ipos = m, [0.0, sign * PAYLOAD["com"], 0.0]
            a, b, c = h["thickness"], h["length"], h["width"]
            p.inertia = [m / 12 * (b * b + c * c), m / 12 * (a * a + c * c), m / 12 * (a * a + b * b)]
            p.explicitinertial = True
    return spec.to_xml()


def model_path(arms):
    path = lindy_robot.T1_DIR / ("T1_23dof_arms_%s.xml" % arms)   # next to the stock model: mesh paths resolve
    xml = build_xml(arms)
    if not path.exists() or path.read_text() != xml:
        lindy_robot._write_atomic(path, xml)
    return path


def patch(arms):
    """Point lindy_robot (and so mj_env, mjw_env, mj_motion, lindy_follow, lindy_sim2sim) at the ARMS model."""
    if arms not in ARMS:
        raise SystemExit("ARMS must be one of %s" % ", ".join(ARMS))
    kinds = ARMS[arms]
    lindy_robot.mjcf_path = lambda: model_path(arms)
    lindy_robot.HAND_BODIES = tuple(hand_body(s, k) for s, k in kinds.items())
    if all(k == "payload" for k in kinds.values()):
        lindy_robot.HAND_MASS_SCALE = PAYLOAD["scale"]
    elif all(k == "stock" for k in kinds.values()):
        lindy_robot.HAND_MASS_SCALE = STOCK_FOREARM_SCALE
    # mixed stock/custom keeps lindy_robot's (0.8, 1.2) for both bodies
    if arms in ("bias", "bias_cap"):
        patch_bias()
    if arms == "bias_cap":
        patch_cap()
    os.environ["LINDY_ARMS"] = arms


def patch_bias():
    """mjw_env draws the payload masses per BIAS instead of U(HAND_MASS_SCALE) on each side (GPU training only)."""
    import torch
    sys.path[:0] = [str(REPO / "external" / "booster_deploy")]   # as lindy_gpu_train does, before mj_env imports it
    import mjw_env
    orig =mjw_env.WarpTrackingEnv._randomize
    setups = list(BIAS["share"])
    share = torch.tensor([BIAS["share"][s] for s in setups])
    extra = torch.tensor([BIAS["extra"][s] for s in setups])   # (setups, 2) kg

    def randomize(self, ids, k):
        orig(self, ids, k)
        pick = torch.multinomial(share.to(self.dev), k, replacement=True, generator=self.gen)
        if not hasattr(self, "setup"):
            self.setup = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.setup[ids] = pick
        j = BIAS["jitter"]
        kg = extra.to(self.dev)[pick] * self._u(1.0 - j, 1.0 + j, (k, 2)) + self._u(*BIAS["held"], (k, 2))
        s = kg / PAYLOAD["mass"]   # payload mass scale
        hb = self.hand_bodies
        mass, inertia = self.mw_mass[ids], self.mw_inertia[ids]
        mass[:, hb] = self.base_mass[hb] * s
        inertia[:, hb] = self.base_inertia[hb] * s[:, :, None]
        self.mw_mass[ids], self.mw_inertia[ids] = mass, inertia

    orig_step = mjw_env.WarpTrackingEnv.step

    def step(self, action):
        setup = self.setup.clone()   # before step: worlds that end draw a new setup
        obs, critic, r, fell, timed_out, terms = orig_step(self, action)
        for i, s in enumerate(setups):   # only logged: the reward is already summed
            m = (setup == i).float()
            terms["rew_" + s] = (r * m).sum() / m.sum().clamp(min=1.0)
        return obs, critic, r, fell, timed_out, terms

    mjw_env.WarpTrackingEnv._randomize = randomize
    mjw_env.WarpTrackingEnv.step = step


def patch_cap():
    """Episode starts: every second of every clip equally often, failing ones up to 1 + SAMPLE_CAP times as often."""
    import mj_env
    import mjw_env
    orig = mjw_env.WarpTrackingEnv._start

    def start(self, k):
        failed = self.bin_failed
        share = (failed / failed.sum().clamp(min=1e-9)).clamp(max=SAMPLE_CAP / self.bins)
        self.bin_failed = share + (1.0 - mj_env.ADAPTIVE_UNIFORM) / self.bins   # _start adds ADAPTIVE_UNIFORM / bins
        out = orig(self, k)
        self.bin_failed = failed
        return out

    mjw_env.WarpTrackingEnv._start = start


def venv_for(script):
    venv = "warp-venv" if Path(script).name in ("lindy_gpu_train.py", "test_mjw_env.py") else "sim-venv"
    return REPO / "external" / venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(arms, script, args):
    script = Path(script)
    if not script.is_file():
        script = TRAINING / script
    py = venv_for(script)
    if Path(sys.prefix).resolve() != py.parents[1].resolve():   # the script's own venv, so it doesn't re-exec itself
        return subprocess.call([str(py), str(Path(__file__).resolve()), arms, str(script), *args])
    patch(arms)
    sys.argv = [str(script), *args]
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0


# ---------------------------------------------------------------- seed: a checkpoint from policy.pt

def seed(policy_dir, run_name, envs=4096, warmup=300, std=0.3):
    py = venv_for("lindy_gpu_train.py")
    if Path(sys.prefix).resolve() != py.parents[1].resolve():
        return subprocess.call([str(py), str(Path(__file__).resolve()), "seed", str(policy_dir), run_name,
                                str(envs), str(warmup), str(std)])
    patch("train")
    sys.path[:0] = [str(REPO / "external" / "booster_deploy")]
    import json
    import math
    import time
    import torch
    import lindy_gpu_train as G
    import mjw_env
    from mj_env import OBS_SIZE

    policy_dir = Path(policy_dir)
    info = json.loads((policy_dir / "info.json").read_text())
    jit = torch.jit.load(str(policy_dir / "policy.pt"), map_location="cpu")
    sd = jit.state_dict()
    env = mjw_env.WarpTrackingEnv(G.motion_file(run_name), envs, seed=1)
    dev = env.dev
    ac = G.build(torch)(OBS_SIZE, 23).to(dev)
    with torch.no_grad():
        for i in (0, 2, 4, 6):
            ac.actor[i].weight.copy_(sd["net.%d.weight" % i])
            ac.actor[i].bias.copy_(sd["net.%d.bias" % i])
        var = sd["std"] ** 2 - 1e-8
        for norm in (ac.obs_norm, ac.critic_norm):
            norm.mean.copy_(sd["mean"])
            norm.var.copy_(var.clamp(min=1e-8))
            norm.count.fill_(1e8)   # trained on ~3e10 steps: don't let the first batches move it
        ac.log_std.fill_(math.log(std))
    # fit the new critic to the frozen actor (same GAE and value loss as lindy_gpu_train)
    opt_c = torch.optim.Adam(list(ac.critic.parameters()), lr=1e-3)
    n, T = envs, G.STEPS_PER_ENV
    env.reset()
    obs, critic = env.obs()
    print("Fitting a critic to %s for %d iterations (actor frozen, std %.2f)" % (policy_dir, warmup, std), flush=True)
    t0 = time.time()
    for it in range(1, warmup + 1):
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
            print("warmup %4d  value loss %.4f  return %.3f  fell %.4f  (%.0f s)"
                  % (it, vl, float(fr.mean()), float(b_done.mean()), time.time() - t0), flush=True)
    opt = torch.optim.Adam(ac.parameters(), lr=1e-4)
    run = G.RUNS / run_name
    run.mkdir(parents=True, exist_ok=True)
    it0 = int(info.get("iteration", 0))
    path = G.save(run, ac, opt, it0, int(info.get("env_steps", 0)), 1e-4, env.bin_failed)
    print("Seed checkpoint: %s\nFine-tune: python training/lindy_stock.py train lindy_gpu_train.py train %s --resume "
          "--start-from %s" % (path, run_name, path))
    return 0


def info():
    import mujoco
    for arms in ARMS:
        patch(arms)
        m = mujoco.MjModel.from_xml_path(str(model_path(arms)))
        arm = {s: sum(m.body_mass[m.body(b).id] for b in range(m.nbody) if m.body(b).name.startswith(s + "_elbow_yaw")
                      or m.body(b).name.startswith(s + "_inspire") or m.body(b).name.startswith(s + "_payload"))
               for s in ("left", "right")}
        print("%-6s total %.2f kg, past the elbow yaw joint: left %.2f, right %.2f kg; randomised %s x %s"
              % (arms, m.body_mass.sum(), arm["left"], arm["right"], lindy_robot.HAND_BODIES, lindy_robot.HAND_MASS_SCALE))
    return 0


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "info":
        return info()
    if argv[0] == "seed":
        return seed(argv[1], argv[2], *[t(x) for t, x in zip((int, int, float), argv[3:])])
    if len(argv) < 2:
        print(__doc__)
        return 1
    return run(argv[0], argv[1], argv[2:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

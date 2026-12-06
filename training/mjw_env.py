"""mj_env.py's TrackingEnv on the GPU: thousands of Lindys at once in MuJoCo Warp, state kept in PyTorch.

Same task as mj_env.py (booster_train's BeyondMimic T1 task ported to MuJoCo): same observation, action,
PD gains, actuator delay, rewards, terminations, start-state noise, pushes and friction/mass randomisation.
It reads every constant and index map from a CPU TrackingEnv, so the two cannot drift apart, and
test_mjw_env.py checks a step on both gives the same observation and reward.

Differences from the CPU env:
  - start sampling is booster_train's own: one failure histogram shared by all worlds;
  - the critic also gets the observation without noise (booster_train's critic is privileged too);
  - physics is float32 on the GPU (MuJoCo Warp), not float64.
"""
import math

import mujoco
import numpy as np
import torch
import warp as wp
import mujoco_warp as mjw

import lindy_robot
import mj_env
from mj_env import (CMD_NOISE, CMD_LAG_FRAMES, ADAPTIVE_KERNEL, ADAPTIVE_UNIFORM, ANCHOR_ORI_LIMIT, ANCHOR_Z_LIMIT, BIN_SECONDS, DECIMATION,
                    DELAY_STEPS, EE_Z_LIMIT, EPISODE_SECONDS, FRICTION_RANGE, JOINT_POS_RANGE, MASS_SCALE, OBS_NOISE,
                    OBS_SIZE, POLICY_DT, POSE_RANGE, PUSH_INTERVAL, REWARD_STD, REWARD_WEIGHT, TRUNK_COM_RANGE,
                    VELOCITY_RANGE)

ADAPTIVE_ALPHA = 0.001        # booster_train commands.py: per step, histogram shared by every world
CONTACTS_PER_WORLD = 32
CONSTRAINT_ROWS_PER_WORLD = 192
CCD_PER_WORLD = 8


# ---------------------------------------------------------------- quaternions, w x y z, torch, last axis

def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


def qconj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def qapply(q, v):
    u = q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + q[..., :1] * t + torch.cross(u, t, dim=-1)


def qyaw(q):
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    zero = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)], -1)


def qangle(a, b):
    return 2.0 * torch.acos(torch.clamp(torch.abs(torch.sum(a * b, -1)), -1.0, 1.0))


def qeuler(r, p, y):
    cr, sr, cp, sp, cy, sy = (torch.cos(r / 2), torch.sin(r / 2), torch.cos(p / 2), torch.sin(p / 2),
                              torch.cos(y / 2), torch.sin(y / 2))
    return torch.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                        cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], -1)


def rot6(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                        2 * (x * z - w * y), 2 * (y * z + w * x)], -1)


# ---------------------------------------------------------------- env

class WarpTrackingEnv:
    """`n` Lindys following a motion (or a library of them) on the GPU. step() takes and returns torch tensors."""

    def __init__(self, motion_path, n, seed=0, device="cuda:0", train=True, graph=True, focus=(), focus_weight=1.0):
        wp.config.quiet = True
        wp.init()
        wp.set_device(device)
        # torch and warp share one CUDA stream, so their kernels run in order (and warp can capture a graph)
        torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream(device)))
        self.n, self.train, self.dev = n, train, torch.device(device)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        ref = mj_env.TrackingEnv(motion_path, train=True)   # constants, index maps and motions, from the CPU env
        self.ref = ref
        dev, f32 = self.dev, torch.float32

        def T(x, dtype=f32):
            return torch.as_tensor(np.asarray(x), dtype=dtype, device=dev)

        self.sim2mj, self.mj2sim = T(ref.sim2mj, torch.long), T(ref.mj2sim, torch.long)
        self.kp, self.kd, self.effort = T(ref.kp), T(ref.kd), T(ref.effort)
        self.live_lo, self.live_hi, self.live_step = T(ref.live_lo), T(ref.live_hi), float(ref.live_step)
        self.default_sim, self.action_scale_sim = T(ref.default_sim), T(ref.action_scale_sim)
        self.soft_lo, self.soft_hi, self.hard_lo, self.hard_hi = (T(ref.soft_lo), T(ref.soft_hi), T(ref.hard_lo),
                                                                  T(ref.hard_hi))
        self.track_motion, self.track_mj = T(ref.track_motion, torch.long), T(ref.track_mj, torch.long)
        self.anchor_motion = ref.anchor_motion
        self.ee_rows = T(ref.ee_rows, torch.long)

        # every motion end to end on the GPU; clip c covers frames [start[c], start[c] + frames[c])
        ms = ref.motions
        self.clip_start = T(np.concatenate([[0], np.cumsum([m.frames for m in ms])[:-1]]), torch.long)
        self.clip_frames = T([m.frames for m in ms], torch.long)
        cat = lambda k: T(np.concatenate([getattr(m, k) for m in ms]))  # noqa: E731
        self.m_joint_pos, self.m_joint_vel = cat("joint_pos"), cat("joint_vel")
        self.m_body_pos, self.m_body_quat = cat("body_pos"), cat("body_quat")
        self.m_body_lin, self.m_body_ang = cat("body_lin_vel"), cat("body_ang_vel")
        self.bin_offset, self.bin_clip = T(ref.bin_offset, torch.long), T(ref.bin_clip, torch.long)
        self.bins = ref.bins
        self.bin_count = torch.bincount(self.bin_clip, minlength=len(ms))
        self.bin_failed = torch.zeros(self.bins, device=dev)
        self.kernel = T(ADAPTIVE_KERNEL)
        # clips whose names start with a `focus` prefix (e.g. "fight") are picked focus_weight times as often
        names = [f.stem for f in mj_env.motion_files(motion_path)] if motion_path is not None else []
        clip_weight = T([focus_weight if n.startswith(tuple(focus)) and focus else 1.0 for n in names] or [1.0])
        self.bin_weight = clip_weight[self.bin_clip]

        # MuJoCo Warp, with the randomised fields batched per world
        mjm = ref.model
        self.mjm = mjm
        batched = {"geom_friction": n, "body_mass": n, "body_inertia": n, "body_ipos": n} if train else {}
        self.m = mjw.put_model(mjm, batch_sizes=batched)
        mjd = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, mjd)
        self.d = mjw.put_data(mjm, mjd, nworld=n, nconmax=CONTACTS_PER_WORLD, njmax=CONSTRAINT_ROWS_PER_WORLD,
                              naconmax=n * CONTACTS_PER_WORLD, naccdmax=n * CCD_PER_WORLD)
        tt = wp.to_torch
        self.qpos, self.qvel, self.ctrl = tt(self.d.qpos), tt(self.d.qvel), tt(self.d.ctrl)
        self.warm = tt(self.d.qacc_warmstart)
        self.xpos, self.xquat, self.cvel, self.subtree_com = (tt(self.d.xpos), tt(self.d.xquat), tt(self.d.cvel),
                                                              tt(self.d.subtree_com))
        if train:
            self.robot_geoms = T(ref.robot_geoms, torch.long)
            self.hand_bodies = T(ref.hand_bodies, torch.long)
            self.mw_friction, self.mw_mass = tt(self.m.geom_friction), tt(self.m.body_mass)
            self.mw_inertia, self.mw_ipos = tt(self.m.body_inertia), tt(self.m.body_ipos)
            self.base_friction, self.base_mass = T(ref.base_friction), T(ref.base_mass)
            self.base_inertia, self.base_ipos = T(ref.base_inertia), T(ref.base_ipos)
        self.anchor_mj = ref.anchor_mj

        # per-world state
        z = lambda *s, dtype=f32: torch.zeros((n,) + s, dtype=dtype, device=dev)  # noqa: E731
        self.clip, self.t, self.steps = z(dtype=torch.long), z(dtype=torch.long), z(dtype=torch.long)
        self.delay = z(dtype=torch.long)
        self.cmd_lag = z(dtype=torch.long)   # frames the policy's target lags behind (training only)
        self.next_push = z()
        self.last_action, self.prev_action = z(23), z(23)
        self.targets = z(3, 23)          # joint targets (mj order) of the last 3 policy steps, newest last
        self.max_steps = int(EPISODE_SECONDS / POLICY_DT)
        self.graph = None
        self.use_graph = graph
        self.lo_vel, self.hi_vel = -T(VELOCITY_RANGE), T(VELOCITY_RANGE)

    # ------------------------------------------------ helpers

    def _u(self, lo, hi, shape):
        return lo + (hi - lo) * torch.rand(shape, generator=self.gen, device=self.dev)

    def _frame(self):
        return self.clip_start[self.clip] + self.t

    def _physics_step(self):
        if not self.use_graph:
            mjw.step(self.m, self.d)
            return
        if self.graph is None:
            mjw.step(self.m, self.d)       # this step for real, which also compiles every kernel
            with wp.ScopedCapture() as cap:   # recorded, not run
                mjw.step(self.m, self.d)
            self.graph = cap.graph
            return
        wp.capture_launch(self.graph)

    # ------------------------------------------------ reset

    def _start(self, k):
        if not self.train:
            return torch.zeros(k, dtype=torch.long, device=self.dev), torch.zeros(k, dtype=torch.long, device=self.dev)
        p = (self.bin_failed + ADAPTIVE_UNIFORM / self.bins) * self.bin_weight
        p = torch.nn.functional.pad(p, (0, len(ADAPTIVE_KERNEL) - 1))
        p = torch.nn.functional.conv1d(p.view(1, 1, -1), self.kernel.flip(0).view(1, 1, -1)).view(-1)
        b = torch.multinomial(p / p.sum(), k, replacement=True, generator=self.gen)
        c = self.bin_clip[b]
        first, nb = self.bin_offset[c], self.bin_count[c]
        frames = self.clip_frames[c]
        u = torch.rand(k, generator=self.gen, device=self.dev)
        t = ((b - first).float() + u) / nb.float() * (frames - 1).float()
        return c, torch.minimum(t.long(), frames - 2)

    def reset(self, ids=None):
        """Reset worlds `ids` (all by default) to a random point of a random motion, with booster_train's noise."""
        if ids is None:
            ids = torch.arange(self.n, device=self.dev)
        k = len(ids)
        if k == 0:
            return
        mask = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        mask[ids] = True
        mjw.reset_data(self.m, self.d, reset=wp.from_torch(mask))
        c, t = self._start(k)
        self.clip[ids], self.t[ids] = c, t
        self.cmd_lag[ids] = torch.randint(CMD_LAG_FRAMES[0], CMD_LAG_FRAMES[1] + 1, (k,), generator=self.gen,
                                          device=self.dev)
        f = self.clip_start[c] + t
        a = self.anchor_motion
        root_pos, root_q = self.m_body_pos[f, a].clone(), self.m_body_quat[f, a].clone()
        lin, ang = self.m_body_lin[f, a].clone(), self.m_body_ang[f, a].clone()
        joints = self.m_joint_pos[f].clone()
        if self.train:
            lo, hi = -torch.as_tensor(POSE_RANGE, device=self.dev, dtype=torch.float32), torch.as_tensor(
                POSE_RANGE, device=self.dev, dtype=torch.float32)
            nz = self._u(lo, hi, (k, 6))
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
        self.qpos[ids, :3], self.qpos[ids, 3:7], self.qpos[ids, 7:] = root_pos, root_q, joints_mj
        self.qvel[ids, :3], self.qvel[ids, 3:6] = lin, qapply(qconj(root_q), ang)
        self.qvel[ids, 6:] = self.m_joint_vel[f][:, self.mj2sim]
        self.warm[ids] = 0.0
        self.last_action[ids] = 0.0
        self.prev_action[ids] = 0.0
        self.targets[ids] = joints_mj.unsqueeze(1)
        self.steps[ids] = 0

    def _randomize(self, ids, k):
        fr = self.base_friction.expand(k, -1, -1).clone()
        fr[:, self.robot_geoms, 0] = self._u(FRICTION_RANGE[0], FRICTION_RANGE[1], (k, 1))
        self.mw_friction[ids] = fr
        s = self._u(MASS_SCALE[0], MASS_SCALE[1], (k, self.mjm.nbody))
        s[:, 0] = 1.0
        lo, hi = lindy_robot.HAND_MASS_SCALE
        s[:, self.hand_bodies] = self._u(lo, hi, (k, len(self.hand_bodies)))
        self.mw_mass[ids] = self.base_mass * s
        self.mw_inertia[ids] = self.base_inertia * s[:, :, None]
        ipos = self.base_ipos.expand(k, -1, -1).clone()
        r = torch.as_tensor(TRUNK_COM_RANGE, device=self.dev, dtype=torch.float32)
        ipos[:, self.anchor_mj] += self._u(-r, r, (k, 3))
        self.mw_ipos[ids] = ipos
        self.delay[ids] = torch.randint(DELAY_STEPS[0], DELAY_STEPS[1] + 1, (k,), generator=self.gen, device=self.dev)
        self.next_push[ids] = self._u(PUSH_INTERVAL[0], PUSH_INTERVAL[1], (k,))

    # ------------------------------------------------ observation and rewards

    def observe(self, target_joint_pos, target_joint_vel, target_trunk_quat, noise):
        q, qd = self.qpos, self.qvel
        parts = [rot6(qmul(qconj(q[:, 3:7]), target_trunk_quat)), qd[:, 3:6],
                 q[:, 7:][:, self.sim2mj] - self.default_sim, qd[:, 6:][:, self.sim2mj]]
        if noise:
            parts = [p + self._u(-n, n, p.shape) for p, n in
                     zip(parts, (OBS_NOISE["ori"], OBS_NOISE["ang_vel"], OBS_NOISE["joint_pos"], OBS_NOISE["joint_vel"]))]
            target_joint_pos = target_joint_pos + self._u(-1, 1, target_joint_pos.shape) * CMD_NOISE["joint_pos"]
            target_joint_vel = target_joint_vel + self._u(-1, 1, target_joint_vel.shape) * CMD_NOISE["joint_vel"]
        return torch.cat([target_joint_pos, target_joint_vel, *parts, self.last_action], -1)

    def obs(self):
        """(policy observation, critic observation without noise)."""
        f = self._frame()
        args = (self.m_joint_pos[f], self.m_joint_vel[f], self.m_body_quat[f, self.anchor_motion])
        clean = self.observe(*args, noise=False)
        if not self.train:
            return clean, clean
        g = torch.maximum(f - self.cmd_lag, self.clip_start[self.clip])   # the suit's target, late
        late = (self.m_joint_pos[g], self.m_joint_vel[g], self.m_body_quat[g, self.anchor_motion])
        return self.observe(*late, noise=True), clean

    def _robot_bodies(self):
        ids = self.track_mj
        pos, quat = self.xpos[:, ids], self.xquat[:, ids]
        ang = self.cvel[:, ids, :3]
        # cvel is about the root's subtree centre of mass; move it to each body origin (mj_objectVelocity)
        lin = self.cvel[:, ids, 3:] - torch.cross(pos - self.subtree_com[:, 1:2], ang, dim=-1)
        return pos, quat, lin, ang

    def rewards(self):
        f = self._frame()
        pos, quat, lin, ang = self._robot_bodies()
        mpos, mquat = self.m_body_pos[f][:, self.track_motion], self.m_body_quat[f][:, self.track_motion]
        a_pos, a_quat, ma_pos, ma_quat = pos[:, 0], quat[:, 0], mpos[:, 0], mquat[:, 0]
        dq = qyaw(qmul(a_quat, qconj(ma_quat)))
        shift = torch.stack([a_pos[:, 0], a_pos[:, 1], ma_pos[:, 2]], -1)
        nb = mpos.shape[1]
        dqb = dq.unsqueeze(1).expand(-1, nb, -1)
        rel_pos = shift.unsqueeze(1) + qapply(dqb, mpos - ma_pos.unsqueeze(1))
        rel_quat = qmul(dqb, mquat)
        err = {
            "anchor_pos": torch.sum((ma_pos - a_pos) ** 2, -1),
            "anchor_ori": qangle(ma_quat, a_quat) ** 2,
            "body_pos": torch.mean(torch.sum((rel_pos - pos) ** 2, -1), -1),
            "body_ori": torch.mean(qangle(rel_quat, quat) ** 2, -1),
            "body_lin_vel": torch.mean(torch.sum((self.m_body_lin[f][:, self.track_motion] - lin) ** 2, -1), -1),
            "body_ang_vel": torch.mean(torch.sum((self.m_body_ang[f][:, self.track_motion] - ang) ** 2, -1), -1),
            "joint_pos": torch.mean((self.qpos[:, 7:][:, self.sim2mj] - self.m_joint_pos[f]) ** 2, -1),  # motion order
        }
        terms = {k: REWARD_WEIGHT[k] * torch.exp(-e / REWARD_STD[k] ** 2) for k, e in err.items()}
        q = self.qpos[:, 7:]
        terms["joint_limit"] = REWARD_WEIGHT["joint_limit"] * torch.sum(
            torch.clamp(self.soft_lo - q, min=0) + torch.clamp(q - self.soft_hi, min=0), -1)
        g = torch.tensor([0.0, 0.0, -1.0], device=self.dev).expand(self.n, 3)
        fell = ((ma_pos[:, 2] - a_pos[:, 2]).abs() > ANCHOR_Z_LIMIT) | (
            (qapply(qconj(ma_quat), g)[:, 2] - qapply(qconj(a_quat), g)[:, 2]).abs() > ANCHOR_ORI_LIMIT) | torch.any(
            (rel_pos[:, self.ee_rows, 2] - pos[:, self.ee_rows, 2]).abs() > EE_Z_LIMIT, -1)
        return terms, fell, err

    # ------------------------------------------------ step

    def act(self, action):
        """One 50 Hz policy step: PD on the joint targets with each world's actuator delay."""
        target = (self.default_sim + action * self.action_scale_sim)[:, self.mj2sim]
        prev = self.targets[:, -1]   # live_safety.SafetyFilter's defaults, as mj_env.live_filter
        target = torch.minimum(torch.maximum(target, prev - self.live_step), prev + self.live_step)
        target = torch.minimum(torch.maximum(target, self.live_lo), self.live_hi)
        self.targets = torch.cat([self.targets[:, 1:], target.unsqueeze(1)], 1)
        # target issued j policy steps ago is active once 4 j + k >= delay, at physics sub-step k
        ar = torch.arange(self.n, device=self.dev)
        for k in range(DECIMATION):
            ago = torch.clamp((self.delay - k + DECIMATION - 1) // DECIMATION, 0, 2)
            tgt = self.targets[ar, 2 - ago]
            q, qd = self.qpos[:, 7:], self.qvel[:, 6:]
            self.ctrl.copy_(torch.clamp(self.kp * (tgt - q) - self.kd * qd, -self.effort, self.effort))
            self._physics_step()
        self.steps += 1
        self.prev_action, self.last_action = self.last_action, action.clone()

    def _push(self):
        due = self.steps.float() * POLICY_DT >= self.next_push
        if not bool(due.any()):
            return
        ids = due.nonzero().squeeze(1)
        v = self._u(self.lo_vel, self.hi_vel, (len(ids), 6))
        self.qvel[ids, :3] += v[:, :3]
        self.qvel[ids, 3:6] += qapply(qconj(self.qpos[ids, 3:7]), v[:, 3:])
        self.next_push[ids] += self._u(PUSH_INTERVAL[0], PUSH_INTERVAL[1], (len(ids),))

    def step(self, action):
        """-> (obs, critic obs, reward, fell, timed_out, terms). Worlds that ended are reset; their obs is the new start."""
        self.act(action)
        if self.train:
            self._push()
        terms, fell, err = self.rewards()
        terms["action_rate"] = REWARD_WEIGHT["action_rate"] * torch.sum((self.last_action - self.prev_action) ** 2, -1)
        reward = sum(terms.values()) * POLICY_DT
        self.t += 1
        timed_out = ~fell & ((self.t >= self.clip_frames[self.clip] - 1) | (self.steps >= self.max_steps))
        if self.train:
            self._record_failures(fell)
        done = fell | timed_out
        final_critic = None
        if self.train and bool(done.any()):
            final_critic = self.obs()[1]      # where timed-out worlds ended, for the value bootstrap
            self.reset(done.nonzero().squeeze(1))
        obs, critic = self.obs()
        if final_critic is None:
            final_critic = critic
        self.final_critic = final_critic
        return obs, critic, reward, fell, timed_out, {k: v.mean() for k, v in terms.items()}

    def _record_failures(self, fell):
        c, t = self.clip[fell], self.t[fell]
        first, nb = self.bin_offset[c], self.bin_count[c]
        b = first + torch.minimum(nb - 1, (t * nb) // torch.clamp(self.clip_frames[c] - 1, min=1))
        counts = torch.bincount(b, minlength=self.bins).float()
        self.bin_failed.mul_(1 - ADAPTIVE_ALPHA).add_(ADAPTIVE_ALPHA * counts)

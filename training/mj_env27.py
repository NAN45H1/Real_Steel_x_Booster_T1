"""Lindy with moving wrists: the follow-me task (mj_env.py) on the 27-joint model with the custom wrist on both arms.

The model is lindy_arm_model.py's T1_23dof_lindy_arms.xml: Booster's 23 joints plus wrist roll and wrist pitch on
each arm. mj_env.py and every working policy stay as they are.

The policy is the same kind as today's: 124 inputs, 23 actions, same layout. The wrists are not the policy's:
they follow their target directly (the suit's wrist angles live, lindy_wrists.py; random smooth targets in
training), as the Ti5 motors will, each on its own position loop. What the policy learns here is to keep its
balance and track the body while 1.3-1.6 kg hands swing about on the wrists. So a 23-joint policy runs here
unchanged (lindy_finetune27.py check), and fine-tuning it here (lindy_finetune27.py train) keeps it usable by
every existing runner; the runner only adds the wrist targets for the Ti5 motors.

(First tried: the wrists as 4 more policy actions with a learned head. In CPU-sized runs that head barely
learned, and a joint wrist + body update wore it133,750 down within a few hundred iterations. Driving the wrists
directly is simpler and is what the hardware does anyway; 2026-12-09.)

The 23 joints are trained as the follow-me policy it133,750 was (branch claude/project-thread-ll7xkc,
2026-12-07): booster_train's BeyondMimic terms, plus the joint-angle reward, noise on the target, and
live_safety's speed and joint limits on every target. (CMD_LAG_FRAMES was GPU-only there and is left out.)

ESTIMATES (until the wrists are measured, see training/WRIST_GANTRY.md): WRIST_KP, WRIST_KD stand in for the Ti5
position loop; the ranges are lindy_arm_model.ARM's.
"""
import math

import gymnasium as gym
import mujoco
import numpy as np

from booster_deploy.robots.t1 import T1_23DOF_CFG as T1
from tasks.beyond_mimic.robots.t1 import T1BeyondMimicControllerCfg

import lindy_arm_model
import lindy_deploy
import live_safety
import mj_env
from mj_env import (ANCHOR, ANCHOR_ORI_LIMIT, ANCHOR_Z_LIMIT, DECIMATION, DELAY_STEPS, EE_Z_LIMIT, END_EFFECTORS,
                    EPISODE_SECONDS, FRICTION_RANGE, JOINT_POS_RANGE, MASS_SCALE, OBS_NOISE, PHYSICS_DT, POLICY_DT,
                    POSE_RANGE, PUSH_INTERVAL, SOFT_LIMIT_FACTOR, STAND_HEIGHT, TRACKED_BODIES, TRUNK_COM_RANGE,
                    VELOCITY_RANGE)
from quat import quat_angle, quat_apply, quat_conj, quat_from_euler, quat_mul, rot6, yaw_quat

WRISTS = ["left_wrist_roll_joint", "left_wrist_pitch_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint"]
OBS_SIZE = mj_env.OBS_SIZE   # 124, as the 23-joint policies

# as it133,750 was trained (ll7xkc mj_env.py / mjw_env.py)
CMD_NOISE = {"joint_pos": 0.02, "joint_vel": 1.5}
REWARD_STD = {"anchor_pos": 0.3, "anchor_ori": 0.4, "body_pos": 0.3, "body_ori": 0.4, "body_lin_vel": 1.0,
              "body_ang_vel": 3.14, "joint_pos": 0.3}
REWARD_WEIGHT = {"anchor_pos": 0.5, "anchor_ori": 0.5, "body_pos": 1.0, "body_ori": 1.0, "body_lin_vel": 1.0,
                 "body_ang_vel": 1.0, "joint_pos": 1.0, "action_rate": -0.1, "joint_limit": -10.0}
HAND_MASS_SCALE = (0.8, 1.2)    # wrist + hand were weighed; cables and grip loads on top

# wrists (ESTIMATES)
WRIST_KP = 10.0                 # Nm/rad
WRIST_KD = 0.5                  # Nm s/rad
WRIST_HOLD_SECONDS = (0.5, 2.0)  # a new random wrist target this often
WRIST_TAU = 0.15                # s: targets are low-pass filtered, so they move like a human wrist
WRIST_STILL = 0.3               # share of episodes with the wrists held at 0 (the library's own case)


class TrackingEnv27(mj_env.TrackingEnv):
    """mj_env.TrackingEnv on the 27-joint model. Methods that don't touch joints (start sampling, pushes, failure
    statistics, body states) are mj_env's own."""

    def __init__(self, motion_path=None, train=True):   # noqa: C901 (mirrors mj_env.TrackingEnv.__init__)
        gym.Env.__init__(self)
        self.train = train
        self.motions = [mj_env.Motion(f) for f in mj_env.motion_files(motion_path)] if motion_path is not None else []
        if train and not self.motions:
            raise ValueError("training needs a motion or a motion library")
        if not train and len(self.motions) > 1:
            raise ValueError("evaluation plays one motion (or none, to follow a live target)")
        self.motion = self.motions[0] if self.motions else None
        p27, _ = lindy_arm_model.write_models()
        self.model = mujoco.MjModel.from_xml_path(str(p27))
        self.model.opt.timestep = PHYSICS_DT
        self.data = mujoco.MjData(self.model)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Box(-10.0, 10.0, (23,), np.float32)

        m = self.model
        jid = lambda n: m.joint(n).id  # noqa: E731
        self.q23 = np.array([m.jnt_qposadr[jid(n)] for n in T1.joint_names])   # mj (Booster) order
        self.v23 = np.array([m.jnt_dofadr[jid(n)] for n in T1.joint_names])
        self.qw = np.array([m.jnt_qposadr[jid(n)] for n in WRISTS])
        self.vw = np.array([m.jnt_dofadr[jid(n)] for n in WRISTS])
        acts = [m.actuator(a).name for a in range(m.nu)]
        if acts != list(T1.joint_names) + WRISTS:
            raise ValueError("actuator order of %s is not Booster's 23 then the wrists" % p27)

        self.sim2mj = np.array([T1.joint_names.index(n) for n in T1.sim_joint_names])
        self.mj2sim = np.argsort(self.sim2mj)
        self.kp = np.array(T1.joint_stiffness)
        self.kd = np.array(T1.joint_damping)
        self.effort = np.array(T1.effort_limit)
        self.default_mj = np.array(T1.default_joint_pos)
        self.default_sim = self.default_mj[self.sim2mj]
        scale = np.array(T1BeyondMimicControllerCfg().policy.action_scale_factors)
        self.action_scale_sim = (scale * self.effort / self.kp)[self.sim2mj]
        self.live_lo, self.live_hi = (np.array(b, float) for b in lindy_deploy.limit_bounds())
        self.live_step = live_safety.MAX_SPEED * POLICY_DT
        rng23 = np.array([m.jnt_range[jid(n)] for n in T1.joint_names])
        mid, half = rng23.mean(1), (rng23[:, 1] - rng23[:, 0]) / 2 * SOFT_LIMIT_FACTOR
        self.soft_lo, self.soft_hi = mid - half, mid + half
        self.hard_lo, self.hard_hi = rng23[:, 0], rng23[:, 1]

        rngw = np.array([m.jnt_range[jid(n)] for n in WRISTS])
        self.wrist_lo, self.wrist_hi = rngw[:, 0], rngw[:, 1]
        midw, halfw = rngw.mean(1), (rngw[:, 1] - rngw[:, 0]) / 2 * SOFT_LIMIT_FACTOR
        self.wrist_soft_lo, self.wrist_soft_hi = midw - halfw, midw + halfw
        self.wrist_effort = m.actuator_forcerange[[m.actuator(n).id for n in WRISTS], 1].copy()

        names = list(T1.sim_body_names)
        self.track_motion = np.array([names.index(n) for n in TRACKED_BODIES])
        self.track_mj = np.array([m.body(n).id for n in TRACKED_BODIES])
        self.anchor_motion = names.index(ANCHOR)
        self.anchor_mj = m.body(ANCHOR).id
        self.ee_rows = np.array([TRACKED_BODIES.index(n) for n in END_EFFECTORS])

        self.robot_geoms = np.where(m.geom_bodyid > 0)[0]
        self.hand_bodies = np.array([m.body(s + "_inspire_hand").id for s in ("left", "right")])
        self.base_friction = m.geom_friction.copy()
        self.base_mass = m.body_mass.copy()
        self.base_inertia = m.body_inertia.copy()
        self.base_ipos = m.body_ipos.copy()

        per_clip = [max(1, int((c.frames - 1) * POLICY_DT // mj_env.BIN_SECONDS) + 1) for c in self.motions]
        self.bin_offset = np.concatenate([[0], np.cumsum(per_clip)[:-1]]).astype(int)
        self.bin_clip = np.repeat(np.arange(len(self.motions)), per_clip)
        self.bins = int(sum(per_clip))
        self.bin_failed = np.zeros(self.bins)
        self.clip = 0
        self.max_steps = int(EPISODE_SECONDS / POLICY_DT) if train else (self.motion.frames if self.motion else 0)
        self.t = 0
        self.wrist_cmd = np.zeros(4)
        self.wrist_cmd_vel = np.zeros(4)

    # ------------------------------------------------ wrist targets (training)

    def _new_wrist_goal(self):
        rng = self.np_random
        self.wrist_goal = rng.uniform(self.wrist_soft_lo, self.wrist_soft_hi) if self.wrist_moving else np.zeros(4)
        self.wrist_goal_until = self.steps + int(rng.uniform(*WRIST_HOLD_SECONDS) / POLICY_DT)

    def _advance_wrist_cmd(self):
        """One 50 Hz step of the random wrist target: low-pass toward a goal that changes every 0.5-2 s."""
        if self.steps >= self.wrist_goal_until:
            self._new_wrist_goal()
        new = self.wrist_cmd + (self.wrist_goal - self.wrist_cmd) * (POLICY_DT / WRIST_TAU)
        self.wrist_cmd_vel = (new - self.wrist_cmd) / POLICY_DT
        self.wrist_cmd = new

    # ------------------------------------------------ observation

    def _obs(self):
        m, t = self.motion, self.t
        return self.observe(m.joint_pos[t], m.joint_vel[t], m.body_quat[t, self.anchor_motion])

    def set_wrists(self, target):
        """Live: the suit's wrist angles (WRISTS order), clipped to the joint ranges. Takes effect next act()."""
        self.wrist_cmd = np.clip(np.asarray(target, float), self.wrist_lo, self.wrist_hi)

    def observe(self, target_joint_pos, target_joint_vel, target_trunk_quat):
        """Policy observation, exactly mj_env's (124 values): the wrists are not in it."""
        d = self.data
        ori = quat_mul(quat_conj(d.qpos[3:7]), target_trunk_quat)
        parts = {
            "ori": rot6(ori),
            "ang_vel": d.qvel[3:6].copy(),
            "joint_pos": d.qpos[self.q23][self.sim2mj] - self.default_sim,
            "joint_vel": d.qvel[self.v23][self.sim2mj].copy(),
        }
        if self.train:
            for k, n in OBS_NOISE.items():
                parts[k] = parts[k] + self.np_random.uniform(-n, n, parts[k].shape)
            target_joint_pos = target_joint_pos + self.np_random.uniform(-1, 1, 23) * CMD_NOISE["joint_pos"]
            target_joint_vel = target_joint_vel + self.np_random.uniform(-1, 1, 23) * CMD_NOISE["joint_vel"]
        return np.concatenate([target_joint_pos, target_joint_vel, parts["ori"], parts["ang_vel"],
                               parts["joint_pos"], parts["joint_vel"], self.last_action]).astype(np.float32)

    # ------------------------------------------------ reset

    def _randomize_model(self):
        rng, mdl = self.np_random, self.model
        mdl.geom_friction[:] = self.base_friction
        mdl.geom_friction[self.robot_geoms, 0] = rng.uniform(*FRICTION_RANGE)
        s = rng.uniform(*MASS_SCALE, size=mdl.nbody)
        s[0] = 1.0
        s[self.hand_bodies] = rng.uniform(*HAND_MASS_SCALE, size=len(self.hand_bodies))
        mdl.body_mass[:] = self.base_mass * s
        mdl.body_inertia[:] = self.base_inertia * s[:, None]
        mdl.body_ipos[:] = self.base_ipos
        mdl.body_ipos[self.anchor_mj] += rng.uniform(-TRUNK_COM_RANGE, TRUNK_COM_RANGE)
        self.delay = int(rng.integers(DELAY_STEPS[0], DELAY_STEPS[1] + 1))
        self.next_push = rng.uniform(*PUSH_INTERVAL)

    def _reset_state(self):
        self.last_action = np.zeros(23)
        self.pending = []
        self.physics_step = 0
        self.steps = 0
        self.wrist_cmd = np.zeros(4)
        self.wrist_cmd_vel = np.zeros(4)
        self.wrist_moving = bool(self.train and self.np_random.uniform() > WRIST_STILL)
        self.wrist_goal, self.wrist_goal_until = np.zeros(4), 0

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        d, rng = self.data, self.np_random
        mujoco.mj_resetData(self.model, d)
        if self.train:
            self._randomize_model()
        else:
            self.delay = 0
            self.next_push = math.inf
        self.clip, t = self._start()
        self.motion = m = self.motions[self.clip]
        self.t = t
        root_pos = m.body_pos[t, self.anchor_motion].copy()
        root_q = m.body_quat[t, self.anchor_motion].copy()
        lin = m.body_lin_vel[t, self.anchor_motion].copy()
        ang = m.body_ang_vel[t, self.anchor_motion].copy()
        joints = m.joint_pos[t].copy()
        if self.train:
            n = rng.uniform(-POSE_RANGE, POSE_RANGE)
            root_pos += n[:3]
            root_q = quat_mul(quat_from_euler(*n[3:]), root_q)
            v = rng.uniform(-VELOCITY_RANGE, VELOCITY_RANGE)
            lin, ang = lin + v[:3], ang + v[3:]
            joints += rng.uniform(-JOINT_POS_RANGE, JOINT_POS_RANGE, 23)
        joints_mj = np.clip(joints[self.mj2sim], self.hard_lo, self.hard_hi)
        d.qpos[:3], d.qpos[3:7], d.qpos[self.q23] = root_pos, root_q, joints_mj
        d.qvel[:3], d.qvel[3:6] = lin, quat_apply(quat_conj(root_q), ang)
        d.qvel[self.v23] = m.joint_vel[t][self.mj2sim]
        mujoco.mj_forward(self.model, d)
        self._reset_state()
        self.target_mj = joints_mj.copy()
        self.issued_mj = joints_mj.copy()
        self.wrist_target = np.zeros(4)
        return self._obs(), {}

    def reset_standing(self):
        """Booster's standing pose, wrists at 0, no randomisation (live following, evaluation)."""
        if self.train:
            raise ValueError("reset_standing is for evaluation envs (train=False)")
        d = self.data
        mujoco.mj_resetData(self.model, d)
        self.delay = 0
        self.next_push = math.inf
        d.qpos[:3] = STAND_HEIGHT
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        d.qpos[self.q23] = self.default_mj
        mujoco.mj_forward(self.model, d)
        self._reset_state()
        self.target_mj = self.default_mj.copy()
        self.issued_mj = self.default_mj.copy()
        self.wrist_target = np.zeros(4)

    # ------------------------------------------------ step

    def live_filter(self, target_mj):
        """live_safety.SafetyFilter's defaults (speed limit, joint limits) on a 23-joint target in mj order."""
        t = np.clip(target_mj, self.issued_mj - self.live_step, self.issued_mj + self.live_step)
        self.issued_mj = np.clip(t, self.live_lo, self.live_hi)
        return self.issued_mj

    def _pd_steps(self, target):
        """target: (23 mj-order targets, 4 wrist targets), applied after the actuator delay."""
        d = self.data
        self.pending.append((self.physics_step + self.delay, target))
        for _ in range(DECIMATION):
            while self.pending and self.pending[0][0] <= self.physics_step:
                self.target_mj, self.wrist_target = self.pending.pop(0)[1]
            q, qd = d.qpos[self.q23], d.qvel[self.v23]
            d.ctrl[:23] = np.clip(self.kp * (self.target_mj - q) - self.kd * qd, -self.effort, self.effort)
            w, wd = d.qpos[self.qw], d.qvel[self.vw]
            d.ctrl[23:] = np.clip(WRIST_KP * (self.wrist_target - w) - WRIST_KD * wd, -self.wrist_effort,
                                  self.wrist_effort)
            mujoco.mj_step(self.model, d)
            self.physics_step += 1

    def act(self, action):
        """One policy action (23) for one 50 Hz step; the wrists go to their current target."""
        action = np.asarray(action, dtype=np.float64)
        target_sim = self.default_sim + action * self.action_scale_sim
        self._pd_steps((self.live_filter(target_sim[self.mj2sim]), self.wrist_cmd.copy()))
        self.steps += 1
        self.prev_action, self.last_action = self.last_action, action
        return action

    def rewards(self):
        """mj_env's reward terms and the joint-angle term (as it133,750's training), and the termination flag.
        errors also has wrist_pos: how far the wrists are from their target (not rewarded: not the policy's)."""
        m, t = self.motion, self.t
        pos, quat, lin, ang = self._robot_bodies()
        mpos = m.body_pos[t, self.track_motion]
        mquat = m.body_quat[t, self.track_motion]
        a_pos, a_quat = pos[0], quat[0]
        ma_pos, ma_quat = mpos[0], mquat[0]
        dq = yaw_quat(quat_mul(a_quat, quat_conj(ma_quat)))
        shift = np.array([a_pos[0], a_pos[1], ma_pos[2]])
        rel_pos = shift + quat_apply(dq, mpos - ma_pos)
        rel_quat = quat_mul(np.broadcast_to(dq, mquat.shape), mquat)
        q = self.data.qpos[self.q23]
        w = self.data.qpos[self.qw]
        err = {
            "anchor_pos": np.sum((ma_pos - a_pos) ** 2),
            "anchor_ori": quat_angle(ma_quat, a_quat) ** 2,
            "body_pos": np.mean(np.sum((rel_pos - pos) ** 2, axis=-1)),
            "body_ori": np.mean(quat_angle(rel_quat, quat) ** 2),
            "body_lin_vel": np.mean(np.sum((m.body_lin_vel[t, self.track_motion] - lin) ** 2, axis=-1)),
            "body_ang_vel": np.mean(np.sum((m.body_ang_vel[t, self.track_motion] - ang) ** 2, axis=-1)),
            "joint_pos": np.mean((q[self.sim2mj] - m.joint_pos[t]) ** 2),
            "wrist_pos": np.mean((w - self.wrist_cmd) ** 2),
        }
        terms = {k: REWARD_WEIGHT[k] * math.exp(-e / REWARD_STD[k] ** 2) for k, e in err.items() if k in REWARD_STD}
        terms["joint_limit"] = REWARD_WEIGHT["joint_limit"] * float(
            np.sum(np.clip(self.soft_lo - q, 0, None) + np.clip(q - self.soft_hi, 0, None)))
        g = np.array([0.0, 0.0, -1.0])
        fell = (abs(ma_pos[2] - a_pos[2]) > ANCHOR_Z_LIMIT
                or abs(quat_apply(quat_conj(ma_quat), g)[2] - quat_apply(quat_conj(a_quat), g)[2]) > ANCHOR_ORI_LIMIT
                or np.any(np.abs(rel_pos[self.ee_rows, 2] - pos[self.ee_rows, 2]) > EE_Z_LIMIT))
        return terms, bool(fell), err

    def step(self, action):
        action = self.act(action)
        if self.train:
            self._push()
        terms, fell, err = self.rewards()
        terms["action_rate"] = REWARD_WEIGHT["action_rate"] * float(np.sum((action - self.prev_action) ** 2))
        reward = sum(terms.values()) * POLICY_DT
        self.t += 1
        if self.train:
            self._advance_wrist_cmd()
        truncated = not fell and (self.t >= self.motion.frames - 1 or self.steps >= self.max_steps)
        if fell and self.train:
            self._record_failure()
        return self._obs(), reward, fell, truncated, {"terms": terms, "errors": err}

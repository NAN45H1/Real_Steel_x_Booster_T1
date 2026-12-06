"""Lindy (Booster T1) copying a motion, or any motion from a library, in MuJoCo: a gymnasium env for CPU training.

Trained on one motion it learns that motion (BeyondMimic). Trained on a library of many motions it becomes a
general tracker: its observation holds only the target's joint angles, joint speeds and trunk orientation for
the current frame, which a live retargeted suit pose also gives, so the same policy can follow an operator.

It is a MuJoCo port of booster_train's BeyondMimic T1 task (Booster-T1-MotionTracking-v0, at the
commit setup_env.py pins), so a policy trained here runs unchanged in booster_deploy, in
lindy_sim2sim.py and on the robot:
  - observation, in this order and in Isaac Lab joint order: motion joint pos + vel (46),
    anchor (trunk) orientation error as the first two rotation-matrix columns (6), trunk angular
    velocity in the trunk frame (3), joint pos - default (23), joint vel (23), last action (23);
  - action: joint position offsets, target = default + action * scale, PD in Booster's gains;
  - 50 Hz policy, physics at 0.005 s x 4 (booster_train's own settings).
Rewards, terminations, start-state noise and pushes are booster_train's. What is simpler here:
per-env failure-based start sampling instead of a shared one, a flat floor, and no
undesired-contact term.
"""
import math
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from booster_deploy.robots.t1 import T1_23DOF_CFG as T1
from tasks.beyond_mimic.robots.t1 import T1BeyondMimicControllerCfg

import lindy_robot
import mj_motion
from quat import quat_angle, quat_apply, quat_conj, quat_from_euler, quat_mul, rot6, yaw_quat

PHYSICS_DT = 0.005
DECIMATION = 4
POLICY_DT = PHYSICS_DT * DECIMATION
EPISODE_SECONDS = 10.0
ANCHOR = "trunk"
STAND_HEIGHT = (0.0, 0.0, 0.6442)  # booster_deploy T1 MujocoControllerCfg init_pos
TRACKED_BODIES = [  # booster_train t1 env_cfg.py body_names
    "trunk", "aahead_pitch_link",
    "left_shoulder_roll_link", "left_elbow_pitch_link", "left_elbow_yaw_link",
    "right_shoulder_roll_link", "right_elbow_pitch_link", "right_elbow_yaw_link",
    "left_hip_roll_link", "left_hip_yaw_link", "left_knee_pitch_link", "left_ankle_pitch_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_hip_yaw_link", "right_knee_pitch_link", "right_ankle_pitch_link",
    "right_ankle_roll_link",
]
END_EFFECTORS = ["left_elbow_yaw_link", "right_elbow_yaw_link", "left_ankle_roll_link", "right_ankle_roll_link"]
OBS_SIZE = 46 + 6 + 3 + 23 + 23 + 23

# booster_train tracking_env_cfg.py
POSE_RANGE = np.array([0.05, 0.05, 0.01, 0.1, 0.1, 0.2])        # x y z roll pitch yaw, +-
VELOCITY_RANGE = np.array([0.5, 0.5, 0.2, 0.52, 0.52, 0.78])    # same order, +-
JOINT_POS_RANGE = 0.1
OBS_NOISE = {"ori": 0.05, "ang_vel": 0.2, "joint_pos": 0.01, "joint_vel": 0.5}
# the target itself is noisy live: suit and retargeting jitter on the joint angles, and the joint speeds are
# frame-to-frame differences of them (live_suit.LiveTarget). Trained with this on top of the robot's own noise.
CMD_NOISE = {"joint_pos": 0.02, "joint_vel": 1.5}
CMD_LAG_FRAMES = (0, 5)   # GPU training: the policy sees the target 0-5 frames (0-100 ms) late, per episode, as the
                          # suit stream will be; rewards still use the current frame (2026-12-06)
# joint_pos (GPU training only, 2026-12-06): BeyondMimic's terms track where the body parts are, not the joint
# angles, yet the exams (lindy_follow, MAX_JOINT_ERROR) and the live robot judge joint angles. Mean squared joint
# error with std 0.3 rad: at the 0.20 rad pass mark it still pays 0.64, so it keeps pulling toward exact.
REWARD_STD = {"anchor_pos": 0.3, "anchor_ori": 0.4, "body_pos": 0.3, "body_ori": 0.4, "body_lin_vel": 1.0,
              "body_ang_vel": 3.14, "joint_pos": 0.3}
REWARD_WEIGHT = {"anchor_pos": 0.5, "anchor_ori": 0.5, "body_pos": 1.0, "body_ori": 1.0, "body_lin_vel": 1.0,
                 "body_ang_vel": 1.0, "joint_pos": 1.0, "action_rate": -0.1, "joint_limit": -10.0}
ANCHOR_Z_LIMIT = 0.25
ANCHOR_ORI_LIMIT = 0.8
EE_Z_LIMIT = 0.25
SOFT_LIMIT_FACTOR = 0.9
DELAY_STEPS = (2, 8)            # physics steps of actuator delay, booster_train's BoosterDelayedPDActuatorCfg
FRICTION_RANGE = (0.3, 1.6)
MASS_SCALE = (0.95, 1.05)
TRUNK_COM_RANGE = np.array([0.025, 0.05, 0.05])
PUSH_INTERVAL = (1.0, 3.0)      # s
# Failure-based start sampling (booster_train commands.py adaptive_*), per env.
BIN_SECONDS = 1.0
ADAPTIVE_UNIFORM = 0.1
ADAPTIVE_ALPHA = 0.01   # per failure (booster_train: 0.001 per step, shared by 4096 envs)
ADAPTIVE_KERNEL = [0.8 ** i for i in range(3)]


# ---------------------------------------------------------------- motion

class Motion:
    """A motion .npz, aligned to its first frame like booster_deploy's MotionLoader."""

    def __init__(self, path):
        d = np.load(path)
        if int(d["fps"][0]) != round(1 / POLICY_DT):
            raise ValueError("%s is %d fps; training needs %d" % (path, int(d["fps"][0]), round(1 / POLICY_DT)))
        if list(d["joint_names"]) != list(T1.sim_joint_names) or list(d["body_names"]) != list(T1.sim_body_names):
            raise ValueError("%s is not in booster_deploy's T1 joint/body order" % path)
        self.joint_pos = d["joint_pos"].astype(np.float64)
        self.joint_vel = d["joint_vel"].astype(np.float64)
        pos, quat = d["body_pos_w"].astype(np.float64), d["body_quat_w"].astype(np.float64)
        lin, ang = d["body_lin_vel_w"].astype(np.float64), d["body_ang_vel_w"].astype(np.float64)
        a = list(T1.sim_body_names).index(ANCHOR)
        origin = pos[0, a] * np.array([1.0, 1.0, 0.0])
        inv_yaw = quat_conj(yaw_quat(quat[0, a]))
        self.body_pos = quat_apply(inv_yaw, pos - origin)
        self.body_quat = quat_mul(np.broadcast_to(inv_yaw, quat.shape), quat)
        self.body_lin_vel = quat_apply(inv_yaw, lin)
        self.body_ang_vel = quat_apply(inv_yaw, ang)
        self.frames = len(self.joint_pos)


# ---------------------------------------------------------------- env

def motion_files(path):
    """A motion .npz, or a folder of them (a motion library: a general policy trains on all of them)."""
    path = Path(path)
    files = sorted(path.glob("*.npz")) if path.is_dir() else [path]
    if not files:
        raise ValueError("no .npz motions in %s" % path)
    return files


class TrackingEnv(gym.Env):
    """One simulated Lindy following a motion. Given a folder, each episode starts somewhere in one of its
    motions, picked by where policies fail most (booster_train's adaptive sampling, across the whole library).
    `train=False` turns off every randomisation and plays the single motion from its first frame."""

    metadata = {"render_modes": []}

    def __init__(self, motion_path=None, train=True):
        self.train = train
        self.motions = [Motion(f) for f in motion_files(motion_path)] if motion_path is not None else []
        if train and not self.motions:
            raise ValueError("training needs a motion or a motion library")
        if not train and len(self.motions) > 1:
            raise ValueError("evaluation plays one motion (or none, to follow a live target)")
        self.motion = self.motions[0] if self.motions else None
        self.model = mj_motion.load_model()
        self.model.opt.timestep = PHYSICS_DT
        self.data = mujoco.MjData(self.model)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)
        self.action_space = gym.spaces.Box(-10.0, 10.0, (23,), np.float32)  # PPO needs bounds; deploy does not clip

        # joint and body index maps: "sim" = Isaac Lab order (policy), "mj" = MJCF / robot order
        mj_names = [self.model.joint(j).name for j in range(1, self.model.njnt)]
        if mj_names != list(T1.joint_names):
            raise ValueError("T1_23dof.xml joint order differs from booster_deploy's T1 joint_names")
        self.sim2mj = np.array([T1.joint_names.index(n) for n in T1.sim_joint_names])  # sim i -> mj index
        self.mj2sim = np.argsort(self.sim2mj)
        self.kp = np.array(T1.joint_stiffness)
        self.kd = np.array(T1.joint_damping)
        self.effort = np.array(T1.effort_limit)
        self.default_mj = np.array(T1.default_joint_pos)
        self.default_sim = self.default_mj[self.sim2mj]
        scale = np.array(T1BeyondMimicControllerCfg().policy.action_scale_factors)
        self.action_scale_sim = (scale * self.effort / self.kp)[self.sim2mj]
        # what live_safety.SafetyFilter does to every target on Lindy, so the policy trains with it
        import lindy_deploy
        import live_safety
        self.live_lo, self.live_hi = (np.array(b, float) for b in lindy_deploy.limit_bounds())
        self.live_step = live_safety.MAX_SPEED * POLICY_DT
        lo, hi = self.model.jnt_range[1:, 0], self.model.jnt_range[1:, 1]
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * SOFT_LIMIT_FACTOR
        self.soft_lo, self.soft_hi = mid - half, mid + half
        self.hard_lo, self.hard_hi = lo, hi

        names = list(T1.sim_body_names)
        self.track_motion = np.array([names.index(n) for n in TRACKED_BODIES])
        self.track_mj = np.array([self.model.body(n).id for n in TRACKED_BODIES])
        self.anchor_motion = names.index(ANCHOR)
        self.anchor_mj = self.model.body(ANCHOR).id
        self.ee_rows = np.array([TRACKED_BODIES.index(n) for n in END_EFFECTORS])

        self.robot_geoms = np.where(self.model.geom_bodyid > 0)[0]
        self.hand_bodies = np.array([self.model.body(n).id for n in lindy_robot.HAND_BODIES])
        self.base_friction = self.model.geom_friction.copy()
        self.base_mass = self.model.body_mass.copy()
        self.base_inertia = self.model.body_inertia.copy()
        self.base_ipos = self.model.body_ipos.copy()

        # start-sampling bins of BIN_SECONDS laid end to end over every motion
        per_clip = [max(1, int((m.frames - 1) * POLICY_DT // BIN_SECONDS) + 1) for m in self.motions]
        self.bin_offset = np.concatenate([[0], np.cumsum(per_clip)[:-1]]).astype(int)
        self.bin_clip = np.repeat(np.arange(len(self.motions)), per_clip)
        self.bins = int(sum(per_clip))
        self.bin_failed = np.zeros(self.bins)
        self.clip = 0
        self.max_steps = int(EPISODE_SECONDS / POLICY_DT) if train else (self.motion.frames if self.motion else 0)
        self.t = 0

    # ------------------------------------------------ state

    def _robot_bodies(self):
        """World pos, quat, lin vel, ang vel of the tracked bodies."""
        d, ids = self.data, self.track_mj
        lin = np.zeros((len(ids), 3))
        ang = np.zeros((len(ids), 3))
        v = np.zeros(6)
        for k, b in enumerate(ids):
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_XBODY, b, v, 0)  # world frame, [ang, lin]
            ang[k], lin[k] = v[:3], v[3:]
        return d.xpos[ids].copy(), d.xquat[ids].copy(), lin, ang

    def _obs(self):
        m, t = self.motion, self.t
        return self.observe(m.joint_pos[t], m.joint_vel[t], m.body_quat[t, self.anchor_motion])

    def observe(self, target_joint_pos, target_joint_vel, target_trunk_quat):
        """Policy observation for a target pose: joint angles and speeds in Isaac Lab order, trunk orientation
        (w x y z) in the frame the robot started in. From a motion file in training, from the suit live."""
        d = self.data
        ori = quat_mul(quat_conj(d.qpos[3:7]), target_trunk_quat)
        parts = {
            "ori": rot6(ori),
            "ang_vel": d.qvel[3:6].copy(),
            "joint_pos": d.qpos[7:][self.sim2mj] - self.default_sim,
            "joint_vel": d.qvel[6:][self.sim2mj].copy(),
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
        s[self.hand_bodies] = rng.uniform(*lindy_robot.HAND_MASS_SCALE, size=len(self.hand_bodies))
        mdl.body_mass[:] = self.base_mass * s
        mdl.body_inertia[:] = self.base_inertia * s[:, None]
        mdl.body_ipos[:] = self.base_ipos
        mdl.body_ipos[self.anchor_mj] += rng.uniform(-TRUNK_COM_RANGE, TRUNK_COM_RANGE)
        self.delay = int(rng.integers(DELAY_STEPS[0], DELAY_STEPS[1] + 1))
        self.next_push = rng.uniform(*PUSH_INTERVAL)

    def _clip_bins(self, c):
        return self.bin_offset[c], int(np.sum(self.bin_clip == c))

    def _start(self):
        """(motion index, start frame)."""
        if not self.train:
            return 0, 0
        p = self.bin_failed + ADAPTIVE_UNIFORM / self.bins
        p = np.convolve(np.pad(p, (0, len(ADAPTIVE_KERNEL) - 1)), ADAPTIVE_KERNEL[::-1], "valid")
        b = self.np_random.choice(self.bins, p=p / p.sum())
        c = int(self.bin_clip[b])
        first, n = self._clip_bins(c)
        frames = self.motions[c].frames
        return c, min(int((b - first + self.np_random.uniform()) / n * (frames - 1)), frames - 2)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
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
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = root_pos, root_q, joints_mj
        d.qvel[:3], d.qvel[3:6] = lin, quat_apply(quat_conj(root_q), ang)  # free joint: angular velocity in body frame
        d.qvel[6:] = m.joint_vel[t][self.mj2sim]
        mujoco.mj_forward(self.model, d)
        self.last_action = np.zeros(23)
        self.target_mj = joints_mj.copy()
        self.issued_mj = joints_mj.copy()
        self.pending = []  # (physics step it takes effect, target)
        self.physics_step = 0
        self.steps = 0
        return self._obs(), {}

    # ------------------------------------------------ step

    def live_filter(self, target_mj):
        """live_safety.SafetyFilter's defaults (speed limit, joint limits) on a target in mj order."""
        t = np.clip(target_mj, self.issued_mj - self.live_step, self.issued_mj + self.live_step)
        self.issued_mj = np.clip(t, self.live_lo, self.live_hi)
        return self.issued_mj

    def _pd_steps(self, target_mj):
        d = self.data
        self.pending.append((self.physics_step + self.delay, target_mj))
        for _ in range(DECIMATION):
            while self.pending and self.pending[0][0] <= self.physics_step:
                self.target_mj = self.pending.pop(0)[1]
            q, qd = d.qpos[7:], d.qvel[6:]
            d.ctrl[:] = np.clip(self.kp * (self.target_mj - q) - self.kd * qd, -self.effort, self.effort)
            mujoco.mj_step(self.model, d)
            self.physics_step += 1

    def _push(self):
        if self.steps * POLICY_DT < self.next_push:
            return
        v = self.np_random.uniform(-VELOCITY_RANGE, VELOCITY_RANGE)
        self.data.qvel[:6] += np.concatenate([v[:3], quat_apply(quat_conj(self.data.qpos[3:7]), v[3:])])
        self.next_push += self.np_random.uniform(*PUSH_INTERVAL)

    def rewards(self):
        """Reward terms and the termination flag, comparing the robot with motion frame self.t."""
        m, t = self.motion, self.t
        pos, quat, lin, ang = self._robot_bodies()
        mpos = m.body_pos[t, self.track_motion]
        mquat = m.body_quat[t, self.track_motion]
        a_pos, a_quat = pos[0], quat[0]                       # trunk is TRACKED_BODIES[0]
        ma_pos, ma_quat = mpos[0], mquat[0]
        # motion bodies moved onto the robot: robot anchor x y, motion anchor z, robot yaw (booster_train)
        dq = yaw_quat(quat_mul(a_quat, quat_conj(ma_quat)))
        shift = np.array([a_pos[0], a_pos[1], ma_pos[2]])
        rel_pos = shift + quat_apply(dq, mpos - ma_pos)
        rel_quat = quat_mul(np.broadcast_to(dq, mquat.shape), mquat)
        err = {
            "anchor_pos": np.sum((ma_pos - a_pos) ** 2),
            "anchor_ori": quat_angle(ma_quat, a_quat) ** 2,
            "body_pos": np.mean(np.sum((rel_pos - pos) ** 2, axis=-1)),
            "body_ori": np.mean(quat_angle(rel_quat, quat) ** 2),
            "body_lin_vel": np.mean(np.sum((m.body_lin_vel[t, self.track_motion] - lin) ** 2, axis=-1)),
            "body_ang_vel": np.mean(np.sum((m.body_ang_vel[t, self.track_motion] - ang) ** 2, axis=-1)),
        }
        terms = {k: REWARD_WEIGHT[k] * math.exp(-e / REWARD_STD[k] ** 2) for k, e in err.items()}
        q = self.data.qpos[7:]
        terms["joint_limit"] = REWARD_WEIGHT["joint_limit"] * float(
            np.sum(np.clip(self.soft_lo - q, 0, None) + np.clip(q - self.soft_hi, 0, None)))
        g = np.array([0.0, 0.0, -1.0])
        fell = (abs(ma_pos[2] - a_pos[2]) > ANCHOR_Z_LIMIT
                or abs(quat_apply(quat_conj(ma_quat), g)[2] - quat_apply(quat_conj(a_quat), g)[2]) > ANCHOR_ORI_LIMIT
                or np.any(np.abs(rel_pos[self.ee_rows, 2] - pos[self.ee_rows, 2]) > EE_Z_LIMIT))
        return terms, bool(fell), err

    def reset_standing(self):
        """Booster's standing pose where booster_deploy starts a policy, no randomisation (live following)."""
        if self.train:
            raise ValueError("reset_standing is for evaluation envs (train=False)")
        d = self.data
        mujoco.mj_resetData(self.model, d)
        self.delay = 0
        self.next_push = math.inf
        d.qpos[:3] = STAND_HEIGHT
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        d.qpos[7:] = self.default_mj
        mujoco.mj_forward(self.model, d)
        self.last_action = np.zeros(23)
        self.target_mj = self.default_mj.copy()
        self.issued_mj = self.default_mj.copy()
        self.pending = []
        self.physics_step = 0
        self.steps = 0

    def act(self, action):
        """Apply one policy action for one 50 Hz step (PD on the joint targets, with the actuator delay)."""
        action = np.asarray(action, dtype=np.float64)
        target_sim = self.default_sim + action * self.action_scale_sim
        self._pd_steps(self.live_filter(target_sim[self.mj2sim]))
        self.steps += 1
        self.prev_action, self.last_action = self.last_action, action
        return action

    def step(self, action):
        action = self.act(action)
        if self.train:
            self._push()
        terms, fell, err = self.rewards()
        terms["action_rate"] = REWARD_WEIGHT["action_rate"] * float(np.sum((action - self.prev_action) ** 2))
        reward = sum(terms.values()) * POLICY_DT
        self.t += 1
        truncated = not fell and (self.t >= self.motion.frames - 1 or self.steps >= self.max_steps)
        if fell and self.train:
            self._record_failure()
        info = {"terms": terms, "errors": err}
        return self._obs(), reward, fell, truncated, info

    def _record_failure(self):
        first, n = self._clip_bins(self.clip)
        b = first + min(n - 1, (self.t * n) // max(self.motion.frames - 1, 1))
        self.bin_failed *= 1 - ADAPTIVE_ALPHA
        self.bin_failed[b] += ADAPTIVE_ALPHA

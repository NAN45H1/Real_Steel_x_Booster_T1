"""Two stock T1s carry one box together (Isaac Lab, manager-based), following the sim doc's "Tracking policy
(InterMimic idea)": one shared PPO policy runs on both robots; each sees its own state, its own upcoming reference,
the box pose and its partner's key points; the reward is body tracking + box tracking + hand-ball contact.

It is booster_train's T1 BeyondMimic task (booster_train/.../robots/t1/motion_tracking) doubled: same robot model
(with the hand-ball collision t1_model.py adds), actuators, 50 Hz control, observations, rewards, terminations and
randomisation per robot. New here: a clip library (each scene plays one clip), the box, commands that keep robot B
and the box on robot A's frame, the box and partner observations, and the box and contact rewards. shared_policy.py turns the two robots into two agents.

    env_cfg = CollabBoxEnvCfg(); env_cfg.scene.num_envs = 8192
    env_cfg.set_library("training/motions/collab_lib")   # collab_library.py output
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from pathlib import Path

import math

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse, quat_error_magnitude, quat_mul, quat_inv
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import booster_train.tasks.manager_based.beyond_mimic.mdp as mdp
from booster_train.assets.robots.booster_t1 import BOOSTER_T1_CFG, T1_ACTION_SCALE
from booster_train.tasks.manager_based.beyond_mimic.mdp.commands import MotionCommand, MotionCommandCfg
from booster_train.tasks.manager_based.beyond_mimic.robots.t1.motion_tracking.env_cfg import FlatEnvCfg
from booster_train.tasks.manager_based.beyond_mimic.robots.t1.motion_tracking.tracking_env_cfg import VELOCITY_RANGE

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t1_model  # noqa: E402

ROBOTS = ("a", "b")
PARTNER = {"a": "b", "b": "a"}
BODY_NAMES = FlatEnvCfg().commands.motion.body_names   # booster_train's 18 tracked T1 bodies
KEYPOINTS = ["trunk", "left_elbow_yaw_link", "right_elbow_yaw_link", "left_ankle_roll_link", "right_ankle_roll_link"]
FUTURE_STEPS = (5, 10, 25)   # 0.1, 0.2, 0.5 s ahead at 50 Hz
BOX_MASS = 3.0               # kg; randomised by the box_mass event
CONTACT_FORCE = 1.0          # N: a ball touching the box


def robot(r: str) -> str:
    return "robot_" + r


# ---------------------------------------------------------------------------------------------------------------
# Commands: a clip library (collab_library.py); each scene plays one clip; robot A's frame drives B and the box


def env_clips(num_envs: int, n_clips: int, device: str) -> torch.Tensor:
    """The clip each scene plays: the one whose box MultiAssetSpawnerCfg(random_choice=False) put there. The spawner
    gives the i-th matched env prim asset i % clips, so walk the env prims in the same order it does."""
    paths = sim_utils.find_matching_prim_paths("/World/envs/env_.*")
    if len(paths) != num_envs:
        raise RuntimeError("found %d env prims, expected %d" % (len(paths), num_envs))
    clips = torch.empty(num_envs, dtype=torch.long, device=device)
    for i, path in enumerate(paths):
        clips[int(path.rsplit("_", 1)[1])] = i % n_clips
    return clips


class ClipMotionCommand(MotionCommand):
    """booster_train's MotionCommand on a clip library: a scene starts, runs and restarts inside its own clip.
    Adaptive sampling is booster_train's (failed 1 s bins get sampled more), with bins per clip."""

    cfg: ClipMotionCommandCfg

    def __init__(self, cfg: ClipMotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        start = np.load(cfg.motion_file)["clip_start"]
        if start[-1] != self.motion.time_step_total:
            raise ValueError("%s: clip_start ends at %d, motion has %d frames"
                             % (cfg.motion_file, start[-1], self.motion.time_step_total))
        n_clips = len(start) - 1
        self.env_clip = env_clips(self.num_envs, n_clips, self.device)
        self.clip_last = torch.tensor(start[1:] - 1, dtype=torch.long, device=self.device)[self.env_clip]
        fps = int(round(1 / (env.cfg.decimation * env.cfg.sim.dt)))
        bins = [(k, b, min(fps, start[k + 1] - b)) for k in range(n_clips) for b in range(start[k], start[k + 1], fps)]
        t = lambda i: torch.tensor([x[i] for x in bins], dtype=torch.long, device=self.device)
        self.bin_clip, self.bin_start, self.bin_len = t(0), t(1), t(2)
        self.frame_bin = torch.repeat_interleave(torch.arange(len(bins), device=self.device), self.bin_len)
        self.bin_count = len(bins)
        self.bin_failed_count = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self._current_bin_failed = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)

    def _adaptive_sampling(self, env_ids: Sequence[int]):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(failed):
            fail_bins = self.frame_bin[torch.clamp(self.time_steps[env_ids][failed], max=self.motion.time_step_total - 1)]
            self._current_bin_failed[:] = torch.bincount(fail_bins, minlength=self.bin_count)
        p = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
        p = p[None, :] * (self.bin_clip[None, :] == self.env_clip[env_ids, None])   # only the scene's own clip
        b = torch.multinomial(p, 1).squeeze(-1)
        self.time_steps[env_ids] = self.bin_start[b] + (torch.rand(len(env_ids), device=self.device)
                                                        * self.bin_len[b]).long()
        p = p / p.sum(dim=-1, keepdim=True)
        h = -(p * (p + 1e-12).log()).sum(dim=-1).mean()
        self.metrics["sampling_entropy"][:] = h / math.log(self.bin_count)
        self.metrics["sampling_top1_prob"][:] = p.max(dim=-1).values.mean()

    def _update_command(self):
        # a scene past its clip's last frame restarts in its clip: put it at the library's end, which the parent
        # treats as "clip over" and resamples
        done = self.time_steps + 1 > self.clip_last
        self.time_steps[done] = self.motion.time_step_total - 1
        super()._update_command()


@configclass
class ClipMotionCommandCfg(MotionCommandCfg):
    class_type: type = ClipMotionCommand


class FollowerMotionCommand(ClipMotionCommand):
    """Robot B's ClipMotionCommand, always on the leader's (robot A's) frame."""

    cfg: FollowerMotionCommandCfg

    def _adaptive_sampling(self, env_ids: Sequence[int]):
        leader: ClipMotionCommand = self._env.command_manager.get_term(self.cfg.leader)
        if leader.motion.time_step_total != self.motion.time_step_total:
            raise ValueError("robot A and B libraries differ in length: %d vs %d frames"
                             % (leader.motion.time_step_total, self.motion.time_step_total))
        self.time_steps[env_ids] = leader.time_steps[env_ids]


@configclass
class FollowerMotionCommandCfg(ClipMotionCommandCfg):
    class_type: type = FollowerMotionCommand
    leader: str = MISSING


class BoxCommand(CommandTerm):
    """The box's reference trajectory (library object.npz) on the leader's frame. Whenever the leader jumps (a reset
    or a clip restart), the box is put where the reference has it."""

    cfg: BoxCommandCfg

    def __init__(self, cfg: BoxCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.box: RigidObject = env.scene[cfg.asset_name]
        data = np.load(cfg.object_file)
        t = lambda k: torch.tensor(data[k], dtype=torch.float32, device=self.device)
        self.ref_pos, self.ref_quat = t("pos_w"), t("quat_w")
        self.ref_lin_vel, self.ref_ang_vel = t("lin_vel_w"), t("ang_vel_w")
        self.ref_contact = torch.tensor(data["contact"], dtype=torch.bool, device=self.device)   # (frames, 4)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.metrics["error_box_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_box_rot"] = torch.zeros(self.num_envs, device=self.device)

    def _leader(self) -> MotionCommand:
        return self._env.command_manager.get_term(self.cfg.leader)

    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.pos_w - self._env.scene.env_origins, self.quat_w], dim=-1)

    @property
    def pos_w(self) -> torch.Tensor:
        return self.ref_pos[self.time_steps] + self._env.scene.env_origins

    @property
    def quat_w(self) -> torch.Tensor:
        return self.ref_quat[self.time_steps]

    @property
    def contact(self) -> torch.Tensor:
        return self.ref_contact[self.time_steps]

    def _update_metrics(self):
        self.metrics["error_box_pos"] = torch.norm(self.pos_w - self.box.data.root_pos_w, dim=-1)
        self.metrics["error_box_rot"] = quat_error_magnitude(self.quat_w, self.box.data.root_quat_w)

    def _place_box(self, env_ids: torch.Tensor):
        ts = self.time_steps[env_ids]
        state = torch.cat([self.ref_pos[ts] + self._env.scene.env_origins[env_ids], self.ref_quat[ts],
                           self.ref_lin_vel[ts], self.ref_ang_vel[ts]], dim=-1)
        self.box.write_root_state_to_sim(state, env_ids=env_ids)

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        if self._leader().motion.time_step_total != len(self.ref_pos):
            raise ValueError("box and robot A libraries differ in length: %d vs %d frames"
                             % (len(self.ref_pos), self._leader().motion.time_step_total))
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self.time_steps[env_ids] = self._leader().time_steps[env_ids]
        self._place_box(env_ids)

    def _update_command(self):
        new = self._leader().time_steps
        jumped = torch.where(new != self.time_steps + 1)[0]
        self.time_steps[:] = new
        if len(jumped):
            self._place_box(jumped)


@configclass
class BoxCommandCfg(CommandTermCfg):
    class_type: type = BoxCommand
    asset_name: str = MISSING
    object_file: str = MISSING
    leader: str = MISSING


# ---------------------------------------------------------------------------------------------------------------
# Observations


def future_joint_pos(env: ManagerBasedRLEnv, command_name: str, steps: Sequence[int]) -> torch.Tensor:
    """The reference joint angles `steps` frames ahead (clamped at the clip's end): the upcoming reference."""
    cmd: ClipMotionCommand = env.command_manager.get_term(command_name)
    return torch.cat([cmd.motion.joint_pos[torch.minimum(cmd.time_steps + k, cmd.clip_last)] for k in steps], dim=-1)


def _in_trunk_frame(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg, pos_w: torch.Tensor) -> torch.Tensor:
    """World points (envs, ..., 3) in the robot's trunk (root) frame."""
    r = env.scene[robot_cfg.name]
    root_pos, root_quat = r.data.root_pos_w, r.data.root_quat_w
    shape = pos_w.shape
    rel = (pos_w - root_pos.view(-1, *[1] * (len(shape) - 2), 3)).reshape(shape[0], -1, 3)
    quat = root_quat[:, None, :].expand(-1, rel.shape[1], -1)
    return quat_apply_inverse(quat, rel).reshape(shape)


def box_pose_b(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg, box_cfg: SceneEntityCfg) -> torch.Tensor:
    """Box position (3) and orientation (first two rotation-matrix columns, 6) in the robot's trunk frame."""
    box = env.scene[box_cfg.name]
    root_quat = env.scene[robot_cfg.name].data.root_quat_w
    pos = _in_trunk_frame(env, robot_cfg, box.data.root_pos_w)
    rot = matrix_from_quat(quat_mul(quat_inv(root_quat), box.data.root_quat_w))[..., :2]
    return torch.cat([pos, rot.reshape(rot.shape[0], -1)], dim=-1)


def box_lin_vel_b(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg, box_cfg: SceneEntityCfg) -> torch.Tensor:
    root_quat = env.scene[robot_cfg.name].data.root_quat_w
    return quat_apply_inverse(root_quat, env.scene[box_cfg.name].data.root_lin_vel_w)


def box_ref_pos_b(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg, command_name: str) -> torch.Tensor:
    """Where the box should be now, in the robot's trunk frame."""
    return _in_trunk_frame(env, robot_cfg, env.command_manager.get_term(command_name).pos_w)


def partner_keypoints_b(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg, partner_cfg: SceneEntityCfg) -> torch.Tensor:
    """The partner's KEYPOINTS bodies (trunk, balls, feet) in this robot's trunk frame, flattened."""
    pos = env.scene[partner_cfg.name].data.body_pos_w[:, partner_cfg.body_ids]
    return _in_trunk_frame(env, robot_cfg, pos).reshape(pos.shape[0], -1)


# ---------------------------------------------------------------------------------------------------------------
# Events


def randomize_joint_default_pos(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg,
                                action_name: str, pos_range: tuple[float, float]) -> None:
    """booster_train's randomize_joint_default_pos ("add", uniform) for a named action term: theirs looks up the
    action term "joint_pos", and here each robot has its own (joint_pos_a, joint_pos_b)."""
    from isaaclab.envs.mdp.events import _randomize_prop_by_op
    asset = env.scene[asset_cfg.name]
    asset.data.default_joint_pos_nominal = torch.clone(asset.data.default_joint_pos[0])
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    pos = _randomize_prop_by_op(asset.data.default_joint_pos.clone(), pos_range, env_ids, slice(None),
                                operation="add", distribution="uniform")[env_ids]
    asset.data.default_joint_pos[env_ids] = pos
    env.action_manager.get_term(action_name)._offset[env_ids] = pos   # the action offset isn't updated by itself


# ---------------------------------------------------------------------------------------------------------------
# Rewards and terminations


def box_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    cmd: BoxCommand = env.command_manager.get_term(command_name)
    return torch.exp(-torch.sum(torch.square(cmd.pos_w - cmd.box.data.root_pos_w), dim=-1) / std**2)


def box_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    cmd: BoxCommand = env.command_manager.get_term(command_name)
    return torch.exp(-quat_error_magnitude(cmd.quat_w, cmd.box.data.root_quat_w) ** 2 / std**2)


def ball_contact_match(env: ManagerBasedRLEnv, command_name: str, sensor_names: Sequence[str]) -> torch.Tensor:
    """Share of the four hand balls whose contact with the box matches the reference (touching or not)."""
    touching = []
    for name in sensor_names:   # A left, A right, B left, B right
        sensor: ContactSensor = env.scene.sensors[name]
        force = sensor.data.force_matrix_w   # (envs, 1 ball, 1 filter = the box, 3)
        touching.append(torch.norm(force, dim=-1).amax(dim=(1, 2)) > CONTACT_FORCE)
    touching = torch.stack(touching, dim=-1)
    return (touching == env.command_manager.get_term(command_name).contact).float().mean(dim=-1)


def bad_box_pos(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    cmd: BoxCommand = env.command_manager.get_term(command_name)
    return torch.norm(cmd.pos_w - cmd.box.data.root_pos_w, dim=-1) > threshold


# ---------------------------------------------------------------------------------------------------------------
# Configuration


@configclass
class CollabSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(friction_combine_mode="multiply",
                                                        restitution_combine_mode="multiply",
                                                        static_friction=1.0, dynamic_friction=1.0),
    )
    robot_a: ArticulationCfg = MISSING
    robot_b: ArticulationCfg = MISSING
    box: RigidObjectCfg = MISSING
    light = AssetBaseCfg(prim_path="/World/light",
                         spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0))
    contact_a = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/RobotA/.*", history_length=3, track_air_time=True,
                                 force_threshold=10.0)
    contact_b = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/RobotB/.*", history_length=3, track_air_time=True,
                                 force_threshold=10.0)
    # one sensor per ball: a PhysX contact filter needs one filter prim per sensor body
    ball_a_left = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/RobotA/left_elbow_yaw_link",
                                   filter_prim_paths_expr=["{ENV_REGEX_NS}/Box"])
    ball_a_right = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/RobotA/right_elbow_yaw_link",
                                    filter_prim_paths_expr=["{ENV_REGEX_NS}/Box"])
    ball_b_left = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/RobotB/left_elbow_yaw_link",
                                   filter_prim_paths_expr=["{ENV_REGEX_NS}/Box"])
    ball_b_right = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/RobotB/right_elbow_yaw_link",
                                    filter_prim_paths_expr=["{ENV_REGEX_NS}/Box"])


@configclass
class ActionsCfg:
    joint_pos_a = mdp.JointPositionActionCfg(asset_name="robot_a", joint_names=[".*"], use_default_offset=True,
                                             scale=T1_ACTION_SCALE)
    joint_pos_b = mdp.JointPositionActionCfg(asset_name="robot_b", joint_names=[".*"], use_default_offset=True,
                                             scale=T1_ACTION_SCALE)


@configclass
class CommandsCfg:   # order matters: the leader first, then its followers
    motion_a = ClipMotionCommandCfg(asset_name="robot_a", resampling_time_range=(1.0e9, 1.0e9), motion_file=MISSING,
                                anchor_body_name="trunk", body_names=BODY_NAMES)
    motion_b = FollowerMotionCommandCfg(asset_name="robot_b", resampling_time_range=(1.0e9, 1.0e9),
                                        motion_file=MISSING, anchor_body_name="trunk", body_names=BODY_NAMES,
                                        leader="motion_a")
    box = BoxCommandCfg(asset_name="box", resampling_time_range=(1.0e9, 1.0e9), object_file=MISSING,
                        leader="motion_a")

    def __post_init__(self):
        for m in (self.motion_a, self.motion_b):   # booster_train's start-state noise, per robot
            m.pose_range = {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01),
                            "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.2, 0.2)}
            m.velocity_range = VELOCITY_RANGE
            m.joint_position_range = (-0.1, 0.1)


def policy_group(r: str) -> ObsGroup:
    """booster_train's T1 policy observation without state estimation (its default T1 task), plus the upcoming
    reference, the box and the partner. Everything is in the robot's own frame, so A and B share one policy."""
    me, cmd = SceneEntityCfg(robot(r)), "motion_" + r
    g = ObsGroup()
    g.command = ObsTerm(func=mdp.generated_commands, params={"command_name": cmd})
    g.future = ObsTerm(func=future_joint_pos, params={"command_name": cmd, "steps": FUTURE_STEPS})
    g.motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": cmd},
                                    noise=Unoise(n_min=-0.05, n_max=0.05))
    g.base_ang_vel = ObsTerm(func=mdp.base_ang_vel, params={"asset_cfg": me}, noise=Unoise(n_min=-0.2, n_max=0.2))
    g.joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": me}, noise=Unoise(n_min=-0.01, n_max=0.01))
    g.joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": me}, noise=Unoise(n_min=-0.5, n_max=0.5))
    g.actions = ObsTerm(func=mdp.last_action, params={"action_name": "joint_pos_" + r})
    g.box = ObsTerm(func=box_pose_b, params={"robot_cfg": me, "box_cfg": SceneEntityCfg("box")},
                    noise=Unoise(n_min=-0.02, n_max=0.02))
    g.partner = ObsTerm(func=partner_keypoints_b,
                        params={"robot_cfg": me, "partner_cfg": SceneEntityCfg(robot(PARTNER[r]), body_names=KEYPOINTS,
                                                                               preserve_order=True)},
                        noise=Unoise(n_min=-0.05, n_max=0.05))
    g.enable_corruption = True
    g.concatenate_terms = True
    return g


def critic_group(r: str) -> ObsGroup:
    """booster_train's privileged critic observation, plus the box (pose, velocity, where it should be) and partner."""
    me, cmd = SceneEntityCfg(robot(r)), "motion_" + r
    g = ObsGroup()
    g.command = ObsTerm(func=mdp.generated_commands, params={"command_name": cmd})
    g.future = ObsTerm(func=future_joint_pos, params={"command_name": cmd, "steps": FUTURE_STEPS})
    g.motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": cmd})
    g.motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": cmd})
    g.body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": cmd})
    g.body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": cmd})
    g.base_lin_vel = ObsTerm(func=mdp.base_lin_vel, params={"asset_cfg": me})
    g.base_ang_vel = ObsTerm(func=mdp.base_ang_vel, params={"asset_cfg": me})
    g.joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": me})
    g.joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": me})
    g.actions = ObsTerm(func=mdp.last_action, params={"action_name": "joint_pos_" + r})
    g.box = ObsTerm(func=box_pose_b, params={"robot_cfg": me, "box_cfg": SceneEntityCfg("box")})
    g.box_lin_vel = ObsTerm(func=box_lin_vel_b, params={"robot_cfg": me, "box_cfg": SceneEntityCfg("box")})
    g.box_ref = ObsTerm(func=box_ref_pos_b, params={"robot_cfg": me, "command_name": "box"})
    g.partner = ObsTerm(func=partner_keypoints_b,
                        params={"robot_cfg": me, "partner_cfg": SceneEntityCfg(robot(PARTNER[r]), body_names=KEYPOINTS,
                                                                               preserve_order=True)})
    g.enable_corruption = False
    g.concatenate_terms = True
    return g


@configclass
class ObservationsCfg:
    policy_a: ObsGroup = MISSING
    policy_b: ObsGroup = MISSING
    critic_a: ObsGroup = MISSING
    critic_b: ObsGroup = MISSING


@configclass
class RewardsCfg:
    """Filled per robot in CollabBoxEnvCfg.__post_init__ (booster_train's terms and weights), plus the box terms."""
    box_pos = RewTerm(func=box_position_error_exp, weight=1.0, params={"command_name": "box", "std": 0.1})
    box_ori = RewTerm(func=box_orientation_error_exp, weight=0.5, params={"command_name": "box", "std": 0.4})
    ball_contact = RewTerm(func=ball_contact_match, weight=0.5,
                           params={"command_name": "box",
                                   "sensor_names": ["ball_a_left", "ball_a_right", "ball_b_left", "ball_b_right"]})
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-1)   # both robots' actions


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    box_pos = DoneTerm(func=bad_box_pos, params={"command_name": "box", "threshold": 0.3})


@configclass
class EventCfg:
    box_material = EventTerm(func=mdp.randomize_rigid_body_material, mode="startup",
                             params={"asset_cfg": SceneEntityCfg("box"), "static_friction_range": (0.4, 1.0),
                                     "dynamic_friction_range": (0.3, 0.8), "restitution_range": (0.0, 0.2),
                                     "num_buckets": 64})
    box_mass = EventTerm(func=mdp.randomize_rigid_body_mass, mode="startup",
                         params={"asset_cfg": SceneEntityCfg("box"), "mass_distribution_params": (0.5, 1.5),
                                 "operation": "scale", "distribution": "uniform", "recompute_inertia": True})


def add_robot_terms(cfg: CollabBoxEnvCfg, r: str) -> None:
    """booster_train's T1 rewards, terminations and randomisation (tracking_env_cfg.py), for robot r."""
    me, cmd, contact = SceneEntityCfg(robot(r)), "motion_" + r, "contact_" + r
    rw, tm, ev = cfg.rewards, cfg.terminations, cfg.events
    setattr(rw, "anchor_pos_" + r, RewTerm(func=mdp.motion_global_anchor_position_error_exp, weight=0.5,
                                           params={"command_name": cmd, "std": 0.3}))
    setattr(rw, "anchor_ori_" + r, RewTerm(func=mdp.motion_global_anchor_orientation_error_exp, weight=0.5,
                                           params={"command_name": cmd, "std": 0.4}))
    setattr(rw, "body_pos_" + r, RewTerm(func=mdp.motion_relative_body_position_error_exp, weight=1.0,
                                         params={"command_name": cmd, "std": 0.3}))
    setattr(rw, "body_ori_" + r, RewTerm(func=mdp.motion_relative_body_orientation_error_exp, weight=1.0,
                                         params={"command_name": cmd, "std": 0.4}))
    setattr(rw, "body_lin_vel_" + r, RewTerm(func=mdp.motion_global_body_linear_velocity_error_exp, weight=1.0,
                                             params={"command_name": cmd, "std": 1.0}))
    setattr(rw, "body_ang_vel_" + r, RewTerm(func=mdp.motion_global_body_angular_velocity_error_exp, weight=1.0,
                                             params={"command_name": cmd, "std": 3.14}))
    setattr(rw, "joint_limit_" + r, RewTerm(func=mdp.joint_pos_limits, weight=-10.0,
                                            params={"asset_cfg": SceneEntityCfg(robot(r), joint_names=[".*"])}))
    setattr(rw, "undesired_contacts_" + r, RewTerm(
        func=mdp.undesired_contacts, weight=-0.1,
        params={"sensor_cfg": SceneEntityCfg(contact, body_names=[
            r"^(?!left_elbow_yaw_link$)(?!right_elbow_yaw_link$)(?!left_ankle_roll_link$)(?!right_ankle_roll_link$).+$"]),
            "threshold": 1.0}))
    setattr(tm, "anchor_pos_" + r, DoneTerm(func=mdp.bad_anchor_pos_z_only,
                                            params={"command_name": cmd, "threshold": 0.25}))
    setattr(tm, "anchor_ori_" + r, DoneTerm(func=mdp.bad_anchor_ori,
                                            params={"asset_cfg": me, "command_name": cmd, "threshold": 0.8}))
    setattr(tm, "ee_body_pos_" + r, DoneTerm(func=mdp.bad_motion_body_pos_z_only, params={
        "command_name": cmd, "threshold": 0.25,
        "body_names": ["left_elbow_yaw_link", "right_elbow_yaw_link", "left_ankle_roll_link", "right_ankle_roll_link"]}))
    setattr(ev, "physics_material_" + r, EventTerm(func=mdp.randomize_rigid_body_material, mode="startup", params={
        "asset_cfg": SceneEntityCfg(robot(r), body_names=".*"), "static_friction_range": (0.3, 1.6),
        "dynamic_friction_range": (0.3, 1.2), "restitution_range": (0.0, 0.5), "num_buckets": 64}))
    setattr(ev, "joint_default_pos_" + r, EventTerm(func=randomize_joint_default_pos, mode="startup", params={
        "asset_cfg": me, "action_name": "joint_pos_" + r, "pos_range": (-0.01, 0.01)}))
    setattr(ev, "base_com_" + r, EventTerm(func=mdp.randomize_rigid_body_com, mode="startup", params={
        "asset_cfg": SceneEntityCfg(robot(r), body_names="trunk"),
        "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)}}))
    setattr(ev, "mass_" + r, EventTerm(func=mdp.randomize_rigid_body_mass, mode="startup", params={
        "asset_cfg": SceneEntityCfg(robot(r), body_names=".*"), "mass_distribution_params": (0.95, 1.05),
        "operation": "scale", "distribution": "uniform", "recompute_inertia": True}))
    setattr(ev, "push_" + r, EventTerm(func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(1.0, 3.0),
                                       params={"velocity_range": VELOCITY_RANGE, "asset_cfg": me}))


@configclass
class CollabBoxEnvCfg(ManagerBasedRLEnvCfg):
    scene: CollabSceneCfg = CollabSceneCfg(num_envs=4096, env_spacing=5.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        if not t1_model.CHECKED_URDF.exists():
            raise FileNotFoundError("%s is missing: run `python training/t1_model.py fix` first" % t1_model.CHECKED_URDF)
        t1 = BOOSTER_T1_CFG.replace(spawn=BOOSTER_T1_CFG.spawn.replace(asset_path=str(t1_model.CHECKED_URDF)))
        self.scene.robot_a = t1.replace(prim_path="{ENV_REGEX_NS}/RobotA")
        self.scene.robot_b = t1.replace(prim_path="{ENV_REGEX_NS}/RobotB")
        for r in ROBOTS:
            setattr(self.observations, "policy_" + r, policy_group(r))
            setattr(self.observations, "critic_" + r, critic_group(r))
            add_robot_terms(self, r)
        # booster_train's simulation settings
        self.decimation = 4
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

    def set_library(self, lib_dir: str | Path) -> None:
        """Point the task at a collab_library.py folder (a.npz, b.npz, object.npz). Scene i plays clip i % clips with
        that clip's box size (one box per clip, so physics is not replicated across scenes)."""
        lib_dir = Path(lib_dir)
        for name in ("a.npz", "b.npz", "object.npz"):
            if not (lib_dir / name).is_file():
                raise FileNotFoundError("%s has no %s: make it with training/collab/collab_library.py" % (lib_dir, name))
        self.commands.motion_a.motion_file = str(lib_dir / "a.npz")
        self.commands.motion_b.motion_file = str(lib_dir / "b.npz")
        self.commands.box.object_file = str(lib_dir / "object.npz")
        sizes = np.load(lib_dir / "object.npz")["size"]
        if len(sizes) > self.scene.num_envs:
            raise ValueError("%d clips but only %d scenes" % (len(sizes), self.scene.num_envs))
        self.scene.replicate_physics = False
        self.scene.box = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Box",
            spawn=sim_utils.MultiAssetSpawnerCfg(
                assets_cfg=[sim_utils.CuboidCfg(size=tuple(float(x) for x in size),
                                                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.5, 0.2)))
                            for size in sizes],
                random_choice=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=BOX_MASS),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                activate_contact_sensors=True,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5)),
        )

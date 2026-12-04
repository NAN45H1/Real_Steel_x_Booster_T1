"""T1 motion CSV (or GMR .pkl) -> the motion .npz that booster_deploy and our MuJoCo training read. No Isaac Lab needed.

A CSV row is: root position x y z (m), root quaternion x y z w, then the 23 joint angles (rad) in
Booster's T1 order (the same order as the joints in T1_23dof.xml). Each frame is posed in MuJoCo and
the world pose of every body is read back (forward kinematics). Velocities are finite differences.

The .npz has the keys booster_train's csv_to_npz.py writes, with joints and bodies in Isaac Lab order
(booster_deploy's sim_joint_names / sim_body_names), quaternions w x y z.
"""
from pathlib import Path

import mujoco
import numpy as np

from booster_deploy.robots.t1 import T1_23DOF_CFG as T1
from booster_assets import BOOSTER_ASSETS_DIR

MJCF = Path(BOOSTER_ASSETS_DIR) / "robots" / "T1" / "T1_23dof.xml"
FPS = 50  # booster_deploy and training both step at 50 Hz
CSV_COLUMNS = 7 + 23


def load_model():
    """Lindy's T1: Booster's T1_23dof.xml (MJCF) with Lindy's hands and wrists (lindy_robot.py)."""
    import lindy_robot
    return mujoco.MjModel.from_xml_path(str(lindy_robot.mjcf_path()))


def read_csv(path):
    """(frames, 30) array. Fails on a header row or the wrong column count."""
    rows = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
    if rows.shape[1] != CSV_COLUMNS:
        raise ValueError("%s has %d columns; a T1 motion needs %d (root xyz, quaternion xyzw, 23 joints)"
                         % (path, rows.shape[1], CSV_COLUMNS))
    return rows


def read_gmr_pkl(path):
    """A GMR (github.com/YanjieZe/GMR) booster_t1 motion -> (CSV-layout rows, fps). GMR saves root_rot as
    x y z w and dof_pos in the same 23-joint order as Booster's CSV."""
    import pickle
    with open(path, "rb") as f:
        d = pickle.load(f)
    dof = np.asarray(d["dof_pos"], dtype=np.float64)
    if dof.shape[1] != 23:
        raise ValueError("%s has %d joints; GMR's 23-joint booster_t1 robot is needed" % (path, dof.shape[1]))
    rows = np.concatenate([np.asarray(d["root_pos"]), np.asarray(d["root_rot"]), dof], axis=1)
    return rows, float(d["fps"])


def read_motion(path, csv_fps):
    """(CSV-layout rows, fps) from a T1 CSV (at csv_fps) or a GMR .pkl (fps stored inside)."""
    if Path(path).suffix == ".pkl":
        return read_gmr_pkl(path)
    return read_csv(path), csv_fps


def csv_to_qpos(rows):
    """CSV rows -> MuJoCo qpos rows (quaternion reordered to w x y z, normalised)."""
    quat = rows[:, [6, 3, 4, 5]]
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    return np.concatenate([rows[:, 0:3], quat, rows[:, 7:]], axis=1)


def resample(qpos, fps_in, fps_out=FPS):
    """Linear interpolation for positions and joints, normalised lerp for the root quaternion."""
    if fps_in == fps_out:
        return qpos
    t_in = np.arange(len(qpos)) / fps_in
    t_out = np.arange(0.0, t_in[-1] + 1e-9, 1.0 / fps_out)
    i = np.clip(np.searchsorted(t_in, t_out, side="right") - 1, 0, len(qpos) - 2)
    a = ((t_out - t_in[i]) * fps_in)[:, None]
    q0, q1 = qpos[i, 3:7], qpos[i + 1, 3:7]
    q1 = np.where((np.sum(q0 * q1, axis=1) < 0)[:, None], -q1, q1)  # shortest way round
    out = (1 - a) * qpos[i] + a * qpos[i + 1]
    out[:, 3:7] = (1 - a) * q0 + a * q1
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out


def quat_ang_vel(quat, dt):
    """World-frame angular velocity from consecutive w x y z quaternions."""
    w = np.zeros((len(quat), 3))
    for k in range(len(quat) - 1):
        mujoco.mju_subQuat(w[k], quat[k + 1], quat[k])  # body-frame rotation q_k -> q_k+1
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat[k])
        w[k] = rot.reshape(3, 3) @ w[k] / dt
    w[-1] = w[-2]
    return w


def motion_from_qpos(model, qpos, fps=FPS):
    """qpos rows at `fps` -> dict of arrays in booster_deploy's motion .npz layout."""
    data = mujoco.MjData(model)
    joint_ids = [model.joint(n).qposadr[0] - 7 for n in T1.sim_joint_names]
    body_ids = [model.body(n).id for n in T1.sim_body_names]
    frames = len(qpos)
    pos = np.zeros((frames, len(body_ids), 3))
    quat = np.zeros((frames, len(body_ids), 4))
    for f in range(frames):
        data.qpos[:] = qpos[f]
        mujoco.mj_kinematics(model, data)
        pos[f] = data.xpos[body_ids]
        quat[f] = data.xquat[body_ids]
    dt = 1.0 / fps
    joints = qpos[:, 7:][:, joint_ids]
    ang = np.stack([quat_ang_vel(quat[:, b], dt) for b in range(len(body_ids))], axis=1)
    return {
        "fps": np.array([fps]),
        "joint_pos": joints.astype(np.float32),
        "joint_vel": np.gradient(joints, dt, axis=0).astype(np.float32),
        "body_pos_w": pos.astype(np.float32),
        "body_quat_w": quat.astype(np.float32),
        "body_lin_vel_w": np.gradient(pos, dt, axis=0).astype(np.float32),
        "body_ang_vel_w": ang.astype(np.float32),
        "joint_names": np.array(T1.sim_joint_names),
        "body_names": np.array(T1.sim_body_names),
    }


def convert(src, out, csv_fps):
    """T1 CSV or GMR .pkl -> motion .npz at 50 fps."""
    model = load_model()
    rows, fps_in = read_motion(src, csv_fps)
    qpos = resample(csv_to_qpos(rows), fps_in)
    motion = motion_from_qpos(model, qpos)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **motion)
    return motion

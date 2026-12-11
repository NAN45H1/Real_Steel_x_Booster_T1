"""Two T1 motions + one box trajectory -> a two-robot clip folder for the Isaac Lab box task (collab_env.py).

    python training/collab/collab_motion.py A.csv B.csv box.csv --fps 30 --box-size 0.40 0.30 0.30 --out training/motions/collab/lift01

A.csv / B.csv: T1 motions (Booster's CSV: root xyz, root quaternion xyzw, 23 joints; or GMR booster_t1 .pkl), one
per robot, in one shared world frame (both retargeted from the same CORE4D take). box.csv: one row per frame,
box centre x y z and quaternion x y z w, same world frame and frame rate. All three must have the same frame count.

Writes into --out:
  a.npz, b.npz   each robot in booster_train's motion format (mj_motion.py), so booster_train's MotionLoader reads them
  object.npz     fps, pos_w, quat_w (w x y z), lin_vel_w, ang_vel_w, size (box edge lengths, m), and contact (frames, 4):
                 whether robot A's left/right ball and robot B's left/right ball should touch the box (= it is lifted)
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mj_motion  # noqa: E402
import t1_model  # noqa: E402

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
LIFTED = 0.03   # m: the box's lowest corner above the floor -> it is being carried


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors v (..., 3) by quaternions q (..., 4, w x y z)."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)


def lowest_foot_z(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """(frames,) the lowest point of the T1's foot collision boxes in each frame."""
    data = mujoco.MjData(model)
    feet = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
            and model.body(model.geom_bodyid[g]).name in FOOT_BODIES]
    if len(feet) != 2:
        raise ValueError("expected one foot box per foot in %s, found %d" % (t1_model.MJCF, len(feet)))
    low = np.empty(len(qpos))
    for f, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        low[f] = min((data.geom_xpos[g] + (CORNERS * model.geom_size[g]) @ data.geom_xmat[g].reshape(3, 3).T)[:, 2].min()
                     for g in feet)
    return low


def on_floor(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    """The motion moved up or down, frame by frame, so that its lower foot is on the floor. GMR scales each person's
    root height by a fixed factor, so the T1's feet float or sink without this. Box carrying has no flight phase."""
    out = qpos.copy()
    out[:, 2] -= lowest_foot_z(model, qpos)
    return out


def box_lowest_z(obj: dict) -> np.ndarray:
    """(frames,) height of the box's lowest corner."""
    half = CORNERS * obj["size"].astype(np.float64) / 2.0
    quat = np.repeat(obj["quat_w"].astype(np.float64)[:, None], 8, axis=1)
    return (obj["pos_w"][:, None, 2] + quat_apply(quat, np.broadcast_to(half, quat.shape[:2] + (3,)))[..., 2]).min(axis=1)


def object_motion(rows: np.ndarray, fps_in: float, size: np.ndarray) -> dict:
    """Box rows (frames, 7: x y z qx qy qz qw) -> object arrays at mj_motion.FPS."""
    if rows.ndim != 2 or rows.shape[1] != 7:
        raise ValueError("a box trajectory needs 7 columns (x y z qx qy qz qw), got %s" % (rows.shape,))
    qpos = mj_motion.csv_to_qpos(rows)   # same layout as a robot root: position, then quaternion reordered to w x y z
    qpos = mj_motion.resample(qpos, fps_in)
    dt = 1.0 / mj_motion.FPS
    return {
        "fps": np.array([mj_motion.FPS]),
        "pos_w": qpos[:, :3].astype(np.float32),
        "quat_w": qpos[:, 3:7].astype(np.float32),
        "lin_vel_w": np.gradient(qpos[:, :3], dt, axis=0).astype(np.float32),
        "ang_vel_w": mj_motion.quat_ang_vel(qpos[:, 3:7], dt).astype(np.float32),
        "size": size.astype(np.float32),
    }


def contacts(obj: dict) -> np.ndarray:
    """(frames, 4) bool, A left, A right, B left, B right ball on the box: all four while the box is off the floor.
    CORE4D's hands are poorly captured and the T1's arms are shorter, so the retargeted balls rarely reach the box;
    the carry itself (box lifted) says when both robots must hold it."""
    return np.repeat((box_lowest_z(obj) > LIFTED)[:, None], 4, axis=1)


def build(path_a: Path, path_b: Path, path_box: Path, fps: float, size: np.ndarray) -> tuple[dict, dict, dict]:
    model = mujoco.MjModel.from_xml_path(str(t1_model.MJCF))   # stock T1: forearm + ball
    motions = []
    for p in (path_a, path_b):
        rows, fps_in = mj_motion.read_motion(p, fps)
        motions.append((rows, fps_in))
    box_rows = np.loadtxt(path_box, delimiter=",", dtype=np.float64, ndmin=2)
    counts = {len(motions[0][0]), len(motions[1][0]), len(box_rows)}
    if len(counts) != 1 or motions[0][1] != motions[1][1]:
        raise ValueError("A, B and the box need the same frame count and rate; got frames %s, fps %s / %s"
                         % (sorted(counts), motions[0][1], motions[1][1]))
    a, b = (mj_motion.motion_from_qpos(model, on_floor(model, mj_motion.resample(mj_motion.csv_to_qpos(r), f)))
            for r, f in motions)
    obj = object_motion(box_rows, motions[0][1], size)
    obj["pos_w"][:, 2] -= min(0.0, float(box_lowest_z(obj).min()))   # a box resting slightly in the floor sits on it
    shift = np.array([*obj["pos_w"][0, :2], 0.0], dtype=np.float32)   # the box starts above the env origin
    obj["pos_w"] = obj["pos_w"] - shift
    for m in (a, b):
        m["body_pos_w"] = m["body_pos_w"] - shift
    obj["contact"] = contacts(obj)
    return a, b, obj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("box", type=Path)
    ap.add_argument("--fps", type=float, required=True, help="frame rate of the CSVs (a .pkl carries its own)")
    ap.add_argument("--box-size", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"), help="edge lengths, m")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    a, b, obj = build(args.a, args.b, args.box, args.fps, np.array(args.box_size))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "a.npz", **a)
    np.savez(args.out / "b.npz", **b)
    np.savez(args.out / "object.npz", **obj)
    touch = obj["contact"].mean(axis=0)
    print("%d frames at %d fps -> %s; reference contact share A-L %.2f A-R %.2f B-L %.2f B-R %.2f"
          % (len(obj["pos_w"]), mj_motion.FPS, args.out, *touch))


if __name__ == "__main__":
    main()

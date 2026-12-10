"""Two T1 motions + one box trajectory -> a two-robot clip folder for the Isaac Lab box task (collab_env.py).

    python training/collab/collab_motion.py A.csv B.csv box.csv --fps 30 --box-size 0.40 0.30 0.30 --out training/motions/collab/lift01

A.csv / B.csv: T1 motions (Booster's CSV: root xyz, root quaternion xyzw, 23 joints; or GMR booster_t1 .pkl), one
per robot, in one shared world frame (both retargeted from the same CORE4D take). box.csv: one row per frame,
box centre x y z and quaternion x y z w, same world frame and frame rate. All three must have the same frame count.

Writes into --out:
  a.npz, b.npz   each robot in booster_train's motion format (mj_motion.py), so booster_train's MotionLoader reads them
  object.npz     fps, pos_w, quat_w (w x y z), lin_vel_w, ang_vel_w, size (box edge lengths, m), and contact (frames, 4):
                 whether robot A's left/right ball and robot B's left/right ball touch the box in the reference
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mj_motion  # noqa: E402
import t1_model  # noqa: E402

BALL_OFFSET = {"left_elbow_yaw_link": (0.0, 0.216, 0.0), "right_elbow_yaw_link": (0.0, -0.216, 0.0)}  # T1_23dof.xml
BALL_RADIUS = 0.031
CONTACT_GAP = 0.03   # m: a ball within this of the box surface counts as touching it in the reference


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors v (..., 3) by quaternions q (..., 4, w x y z)."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def box_distance(p: np.ndarray, box_pos: np.ndarray, box_quat: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Distance (frames,) from points p (frames, 3) to the surface of a box; 0 inside."""
    local = quat_apply(quat_conj(box_quat), p - box_pos)
    return np.linalg.norm(np.maximum(np.abs(local) - size / 2.0, 0.0), axis=-1)


def ball_positions(motion: dict) -> np.ndarray:
    """(frames, 2, 3) world centres of the left and right hand balls of one robot motion."""
    names = list(motion["body_names"])
    out = []
    for link, offset in BALL_OFFSET.items():
        i = names.index(link)
        out.append(motion["body_pos_w"][:, i] + quat_apply(motion["body_quat_w"][:, i].astype(np.float64), np.array(offset)))
    return np.stack(out, axis=1)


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


def contacts(a: dict, b: dict, obj: dict) -> np.ndarray:
    """(frames, 4) bool: A left, A right, B left, B right ball touching the box in the reference."""
    balls = np.concatenate([ball_positions(a), ball_positions(b)], axis=1)
    pos, quat, size = obj["pos_w"].astype(np.float64), obj["quat_w"].astype(np.float64), obj["size"].astype(np.float64)
    return np.stack([box_distance(balls[:, k], pos, quat, size) - BALL_RADIUS < CONTACT_GAP for k in range(4)], axis=1)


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
    a, b = (mj_motion.motion_from_qpos(model, mj_motion.resample(mj_motion.csv_to_qpos(r), f)) for r, f in motions)
    obj = object_motion(box_rows, motions[0][1], size)
    shift = np.array([*obj["pos_w"][0, :2], 0.0], dtype=np.float32)   # the box starts above the env origin
    obj["pos_w"] = obj["pos_w"] - shift
    for m in (a, b):
        m["body_pos_w"] = m["body_pos_w"] - shift
    obj["contact"] = contacts(a, b, obj)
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

"""CORE4D-Real (two people + one object) -> two T1 motions + a box trajectory, the inputs of collab_motion.py.

Body only, as Wenyan's email says (CORE4D's hands are poorly captured): each person goes through GMR's SMPL-X -> T1
retargeting (github.com/YanjieZe/GMR, smplx_to_t1.json). Run in a venv with GMR installed (pip install -e GMR):

    python training/collab/core4d_to_t1.py list --v1 ~/mike/data/CORE4D_v1/human_object_motions --v2 ~/mike/data/CORE4D --category box
    python training/collab/core4d_to_t1.py convert 20231011/025 --v1 ... --v2 ... --smplx ~/mike/data/smplx/models \
        --out training/motions/collab/core4d/20231011_025
    python training/collab/collab_motion.py OUT/a.csv OUT/b.csv OUT/box.csv --fps 15 --box-size $(cat OUT/box_size.txt) \
        --out training/motions/collab/20231011_025

Data: people from CORE4D v2 (person_1/2/result.npz: SMPL-X global_orient, body_pose, transl, betas per frame), the
object from v1 (smooth_objposes.npy: (frames, 4, 4) world transforms, object_metadata.json: its mesh). Frame i of the
object is frame i of the people (same count in all 883 shared sequences); CORE4D captures at 15 fps (paper, sec. 3).

One world for both robots and the box: the scene is turned so that up is +z (CORE4D's up is estimated from the
people's head-over-pelvis direction) and the floor (lowest body vertex over the clip) is moved to z = 0. GMR scales a
person's root position about the world origin by smplx_to_t1.json's pelvis factor (0.6 at the 1.8 m height it
assumes, which we pass for both people), so the box position and size get the same factor and the layout holds.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import smplx
import torch
from scipy.spatial.transform import Rotation as R
from smplx.joint_names import JOINT_NAMES

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import IK_CONFIG_DICT

FPS = 15
HUMAN_HEIGHT = 1.8   # smplx_to_t1.json's human_height_assumption: GMR's scale factors then apply as written
HEAD, PELVIS = JOINT_NAMES.index("head"), JOINT_NAMES.index("pelvis")
MAX_BOX_EDGE = 1.5   # m, before scaling: a bigger "box" means the mesh isn't in metres


def scene_scale() -> float:
    cfg = json.loads(Path(IK_CONFIG_DICT["smplx"]["booster_t1"]).read_text())
    return cfg["human_scale_table"][cfg["human_root_name"]] * HUMAN_HEIGHT / cfg["human_height_assumption"]


def load_person(path: Path, model_dir: Path) -> tuple[dict, smplx.SMPLX]:
    d = np.load(path)
    model = smplx.create(str(model_dir), "smplx", gender="neutral", use_pca=False, num_betas=10)
    n = len(d["transl"])
    out = model(betas=torch.tensor(d["betas"].mean(axis=0, keepdims=True)).float(),
                global_orient=torch.tensor(d["global_orient"]).float(),
                body_pose=torch.tensor(d["body_pose"].reshape(n, 63)).float(),
                transl=torch.tensor(d["transl"]).float(),
                left_hand_pose=torch.zeros(n, 45), right_hand_pose=torch.zeros(n, 45),
                jaw_pose=torch.zeros(n, 3), leye_pose=torch.zeros(n, 3), reye_pose=torch.zeros(n, 3),
                expression=torch.zeros(n, 10), return_full_pose=True)
    return {"joints": out.joints.detach().numpy(), "vertices": out.vertices.detach().numpy(),
            "full_pose": out.full_pose.detach().numpy().reshape(n, -1, 3)}, model


def up_rotation(people: list[dict]) -> R:
    """The rotation that turns CORE4D's up (mean head-over-pelvis direction) into +z."""
    up = np.concatenate([p["joints"][:, HEAD] - p["joints"][:, PELVIS] for p in people]).mean(axis=0)
    up /= np.linalg.norm(up)
    axis = np.cross(up, [0.0, 0.0, 1.0])
    angle = np.arccos(np.clip(up[2], -1.0, 1.0))
    if np.linalg.norm(axis) < 1e-9:
        return R.identity() if up[2] > 0 else R.from_euler("x", np.pi)
    return R.from_rotvec(axis / np.linalg.norm(axis) * angle)


def gmr_frames(person: dict, model: smplx.SMPLX, world: R, shift: np.ndarray) -> list[dict]:
    """GMR's per-frame human data ({joint: (position, quaternion w x y z)}), in the turned and shifted world."""
    names, parents = JOINT_NAMES[: len(model.parents)], model.parents
    frames = []
    for f in range(len(person["joints"])):
        rots: list[R] = []
        frame = {}
        for i, name in enumerate(names):
            local = R.from_rotvec(person["full_pose"][f, i])
            rots.append(local if i == 0 else rots[parents[i]] * local)
            pos = world.apply(person["joints"][f, i]) + shift
            frame[name] = (pos, (world * rots[i]).as_quat(scalar_first=True))
        frames.append(frame)
    return frames


def retarget(frames: list[dict]) -> np.ndarray:
    """GMR booster_t1 -> Booster CSV rows (root xyz, quaternion x y z w, 23 joints)."""
    gmr = GMR(src_human="smplx", tgt_robot="booster_t1", actual_human_height=HUMAN_HEIGHT, verbose=False)
    rows = []
    for frame in frames:
        q = gmr.retarget(frame)
        rows.append(np.concatenate([q[:3], q[[4, 5, 6, 3]], q[7:]]))
    rows = np.array(rows)
    if rows.shape[1] != 30:
        raise ValueError("GMR booster_t1 gave %d joints, expected 23" % (rows.shape[1] - 7))
    return rows


def box_rows(poses: np.ndarray, mesh_path: Path, world: R, shift: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Object world transforms (frames, 4, 4) -> box CSV rows (centre xyz, quaternion xyzw) and edge lengths, scaled."""
    v = np.array([[float(x) for x in line.split()[1:4]] for line in mesh_path.read_text().splitlines() if line.startswith("v ")])
    lo, hi = v.min(axis=0), v.max(axis=0)
    size, centre = hi - lo, (hi + lo) / 2
    if size.max() > MAX_BOX_EDGE:
        raise ValueError("%s is %s m across: not in metres?" % (mesh_path, size))
    rot = world * R.from_matrix(poses[:, :3, :3])
    pos = world.apply(poses[:, :3, 3] + np.einsum("fij,j->fi", poses[:, :3, :3], centre)) + shift
    return np.concatenate([pos * scale, rot.as_quat()], axis=1), size * scale


def object_mesh(seq_dir: Path, objects: Path) -> Path:
    meta = json.loads((seq_dir / "object_metadata.json").read_text())
    category, name = Path(meta["obj_model_path"]).parts[-3], Path(meta["obj_model_path"]).name
    path = objects / category / name
    if not path.is_file():
        raise FileNotFoundError("object mesh %s (from %s) is missing" % (path, meta["obj_model_path"]))
    return path


def convert(seq: str, args: argparse.Namespace) -> None:
    v1, v2 = args.v1 / seq, args.v2 / seq
    poses = np.load(v1 / "smooth_objposes.npy")
    loaded = [load_person(v2 / p / "result.npz", args.smplx) for p in ("person_1", "person_2")]
    people = [p for p, _ in loaded]
    if not all(len(p["joints"]) == len(poses) for p in people):
        raise ValueError("%s: object has %d frames, people %s" % (seq, len(poses), [len(p["joints"]) for p in people]))
    world = up_rotation(people)
    floor = min(world.apply(p["vertices"].reshape(-1, 3))[:, 2].min() for p in people)
    shift = np.array([0.0, 0.0, -floor])
    scale = scene_scale()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (person, model) in zip(("a", "b"), loaded):
        np.savetxt(args.out / (name + ".csv"), retarget(gmr_frames(person, model, world, shift)), delimiter=",")
    rows, size = box_rows(poses, object_mesh(args.v1 / seq, args.objects), world, shift, scale)
    np.savetxt(args.out / "box.csv", rows, delimiter=",")
    (args.out / "box_size.txt").write_text("%.4f %.4f %.4f\n" % tuple(size))
    print("%s: %d frames at %d fps, box %s m (scaled %.2f) -> %s" % (seq, len(poses), FPS, np.round(size, 3), scale, args.out))


def list_sequences(args: argparse.Namespace) -> None:
    labels = json.loads((args.v2 / "action_labels.json").read_text())
    for meta in sorted(args.v1.glob("*/*/object_metadata.json")):
        seq = "/".join(meta.parent.parts[-2:])
        path = json.loads(meta.read_text())["obj_model_path"]
        if Path(path).parts[-3] != args.category or not (args.v2 / seq / "person_1" / "result.npz").is_file():
            continue
        frames = len(np.load(meta.parent / "smooth_objposes.npy", mmap_mode="r"))
        print("%s %-12s %4d frames %5.1f s  %s" % (seq, labels.get(seq, "?"), frames, frames / FPS, Path(path).name))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "convert"])
    ap.add_argument("sequence", nargs="?", help="e.g. 20231011/025 (convert)")
    ap.add_argument("--v1", type=Path, required=True, help="CORE4D_Real/human_object_motions (v1: object poses)")
    ap.add_argument("--v2", type=Path, required=True, help="CORE4D-Real v2 root (person_1/2 result.npz, action_labels.json)")
    ap.add_argument("--objects", type=Path, help="object_models folder (default: V2/object_models)")
    ap.add_argument("--smplx", type=Path, help="folder that holds smplx/SMPLX_NEUTRAL.npz")
    ap.add_argument("--category", default="box")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    args.objects = args.objects or args.v2 / "object_models"
    if args.cmd == "list":
        list_sequences(args)
        return
    if not (args.sequence and args.smplx and args.out):
        ap.error("convert needs a sequence, --smplx and --out")
    convert(args.sequence, args)


if __name__ == "__main__":
    main()

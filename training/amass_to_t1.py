"""AMASS clips (SMPL-X "N" .npz) -> Booster T1 motion CSVs, through the same retargeter as the live suit.

    python training/amass_to_t1.py AMASS_DIR --model SMPLX_MODEL_DIR --out training/motions/amass_csv
    python training/lindy_mj_train.py motion training/motions/amass_csv --library lafan1

Like bvh_to_t1.py for LAFAN1: each clip's body joints (from the SMPL-X model, metres, Z-up) become the
suit bones at the same place on the body, then rokoko_to_t1's retargeter (GMR's recipe) makes T1 frames,
cut into 10 s pieces and kept only if the T1 could plausibly do them (bvh_to_t1.chunk_ok). On top, a clip
is dropped if its markers jitter (JITTER) or its feet slide while planted (SLIDE): AMASS quality varies.

AMASS (amass.is.tue.mpg.de) and SMPL-X (smpl-x.is.tue.mpg.de) are non-commercial licences that Mike
accepted himself: the retargeted motions and anything trained on them stay out of the public repo.
Needs `pip install smplx` (and torch) in the Python that runs this.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bvh_to_t1 as bt  # noqa: E402
import rokoko_to_t1 as rt  # noqa: E402

# SMPL-X joint index -> the suit bone at the same place on the body (as bvh_to_t1.LAFAN1_BONES)
SMPLX_BONES = {"spine": 6, "neck": 12,
               "leftUpperArm": 16, "leftLowerArm": 18, "leftHand": 20,
               "leftUpLeg": 1, "leftLeg": 4, "leftFoot": 7, "leftToe": 10,
               "rightUpperArm": 17, "rightLowerArm": 19, "rightHand": 21,
               "rightUpLeg": 2, "rightLeg": 5, "rightFoot": 8, "rightToe": 11}
SKIP = ("crawl", "fall", "lie", "lying", "sit", "kneel", "floor", "ground", "stairs", "climb", "jumping_jack_floor")
JITTER = 0.012      # m: median frame-to-frame change of acceleration (at 50 fps) above this = noisy markers
SLIDE = 0.06        # m/s: median foot speed while it should be planted (within PLANTED of its lowest)
PLANTED = 0.02      # m


def smplx_joints(npz, model_dir, device="cpu"):
    """(joint positions (F, 22, 3) in metres, Z-up; frame rate) for an AMASS SMPL-X N clip."""
    import smplx
    import torch
    d = np.load(npz, allow_pickle=True)
    if "pose_body" not in d.files:
        raise ValueError("not an AMASS SMPL-X clip")
    gender = str(d["gender"]) if "gender" in d.files else "neutral"
    F = len(d["trans"])
    nb = len(d["betas"])
    model = smplx.create(str(model_dir), model_type="smplx", gender=gender, num_betas=nb, use_pca=False,
                         flat_hand_mean=True, batch_size=F).to(device)
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
    with torch.no_grad():
        out = model(betas=t(np.repeat(d["betas"][None], F, 0)), global_orient=t(d["root_orient"]),
                    body_pose=t(d["pose_body"]), transl=t(d["trans"]),
                    left_hand_pose=torch.zeros(F, 45, device=device), right_hand_pose=torch.zeros(F, 45, device=device),
                    jaw_pose=torch.zeros(F, 3, device=device), leye_pose=torch.zeros(F, 3, device=device),
                    reye_pose=torch.zeros(F, 3, device=device), expression=torch.zeros(F, model.num_expression_coeffs,
                                                                                       device=device))
    fps = float(d["mocap_frame_rate"]) if "mocap_frame_rate" in d.files else float(d.get("mocap_framerate", 120))
    return out.joints[:, :22].cpu().numpy(), fps


def suit_bones(joints):
    """SMPL-X joints (Z-up, m) -> suit bones as bvh_to_t1 gives them for LAFAN1 (Y-up, cm)."""
    yup = np.stack([joints[..., 0], joints[..., 2], -joints[..., 1]], axis=-1) * 100.0
    return {b: yup[:, j] for b, j in SMPLX_BONES.items()}


def quality(pos):
    """('', ...) if the clip looks clean, else why not: jittery markers or sliding planted feet."""
    jerk = np.median(np.abs(np.diff(pos["leftHand"] / 100.0, 3, axis=0)).sum(1))
    if jerk > JITTER:
        return "jitter %.3f" % jerk
    for s in ("left", "right"):
        f = pos[s + "Foot"] / 100.0
        speed = np.linalg.norm(np.diff(f[:, [0, 2]], axis=0), axis=1) * rt.FPS
        planted = f[1:, 1] < f[:, 1].min() + PLANTED
        if planted.any() and np.median(speed[planted]) > SLIDE:
            return "%s foot slides %.2f m/s" % (s, np.median(speed[planted]))
    return ""


def convert(npz, model_dir, out_dir, robot, name):
    joints, fps = smplx_joints(npz, model_dir)
    pos = suit_bones(joints)
    pos = rt.resample(np.arange(len(joints)) / fps, pos)
    if len(pos["spine"]) < bt.MIN_CHUNK_SECONDS * rt.FPS:
        return 0, 0, "too short"
    why = quality(pos)
    if why:
        return 0, 0, why
    ref = bt.standing_frame(pos)
    rows, _ = rt.retarget(pos, robot, ref=ref)
    n = int(bt.CHUNK_SECONDS * rt.FPS)
    kept, total = 0, 0
    for k, start in enumerate(range(0, len(rows), n)):
        piece = rows[start:start + n]
        if len(piece) < bt.MIN_CHUNK_SECONDS * rt.FPS:
            continue
        total += 1
        piece, soles = bt.put_on_floor(piece, robot)
        ok, _ = bt.chunk_ok(piece, soles)
        if ok:
            rt.write_csv(piece, Path(out_dir) / ("%s_%03d.csv" % (name, k)))
            kept += 1
    return kept, total, ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="folder of AMASS SMPL-X N .npz clips (searched recursively)")
    ap.add_argument("--model", required=True, help="folder holding smplx/SMPLX_{NEUTRAL,MALE,FEMALE}.npz")
    ap.add_argument("--out", default=str(rt.REPO / "training" / "motions" / "amass_csv"))
    ap.add_argument("--max-clips", type=int, default=0, help="stop after this many clips (0 = all)")
    args = ap.parse_args(argv)
    src = Path(args.src)
    files = [f for f in sorted(src.rglob("*.npz")) if not f.name.endswith(("shape.npz", "neutral_stagei.npz"))
             and not any(s in str(f).lower() for s in SKIP)]
    if args.max_clips:
        files = files[:args.max_clips]
    robot = rt.T1()
    kept_all = dropped = 0
    for f in files:
        name = "amass_" + "_".join((src.parent.name, src.name) + f.relative_to(src).with_suffix("").parts).replace(" ", "")
        try:
            kept, total, why = convert(f, args.model, args.out, robot, name)
        except Exception as e:   # one bad clip must not stop the batch
            kept, total, why = 0, 0, "error: %s" % e
        kept_all += kept
        dropped += bool(why)
        print("%-60s %s" % (name[:60], why or "%d of %d pieces kept" % (kept, total)), flush=True)
    print("%d pieces from %d clips (%d dropped for quality) in %s" % (kept_all, len(files), dropped, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

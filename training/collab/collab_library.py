"""Join collab_motion.py clip folders into one clip library that collab_env.py trains on (numpy only):

    python training/collab/collab_library.py OUT_DIR CLIP_DIR [CLIP_DIR ...]
    python training/collab/collab_library.py training/motions/collab_lib training/motions/collab/*/

OUT_DIR gets a.npz, b.npz and object.npz: each clip's frames one after another, plus clip_start (clips + 1 frame
indices: clip k is frames clip_start[k] .. clip_start[k+1] - 1) and clip_names. object.npz's size is per clip (clips, 3).
a.npz and b.npz stay booster_train MotionLoader files (it ignores the extra keys).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

MOTION_FRAMES = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
OBJECT_FRAMES = ("pos_w", "quat_w", "lin_vel_w", "ang_vel_w", "contact")


def _same(files: list[dict], key: str) -> np.ndarray:
    first = files[0][key]
    for f in files[1:]:
        if not np.array_equal(f[key], first):
            raise ValueError("clips disagree on %s" % key)
    return first


def join_motion(files: list[dict]) -> dict:
    out = {k: np.concatenate([f[k] for f in files]) for k in MOTION_FRAMES}
    for k in ("fps", "body_names", "joint_names"):
        if k in files[0]:
            out[k] = _same(files, k)
    return out


def join_object(files: list[dict]) -> dict:
    out = {k: np.concatenate([f[k] for f in files]) for k in OBJECT_FRAMES}
    out["fps"] = _same(files, "fps")
    out["size"] = np.stack([f["size"] for f in files]).astype(np.float32)
    return out


def build(clips: list[Path], out_dir: Path) -> None:
    if not clips:
        raise ValueError("no clips given")
    load = lambda name: [dict(np.load(c / name)) for c in clips]
    a, b, obj = load("a.npz"), load("b.npz"), load("object.npz")
    for c, fa, fb, fo in zip(clips, a, b, obj):
        n = {len(fa["joint_pos"]), len(fb["joint_pos"]), len(fo["pos_w"])}
        if len(n) != 1:
            raise ValueError("%s: a, b and object differ in length %s" % (c, sorted(n)))
    lengths = [len(f["joint_pos"]) for f in a]
    meta = {"clip_start": np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
            "clip_names": np.array([c.name for c in clips])}
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "a.npz", **join_motion(a), **meta)
    np.savez(out_dir / "b.npz", **join_motion(b), **meta)
    np.savez(out_dir / "object.npz", **join_object(obj), **meta)
    print("%d clips, %d frames -> %s" % (len(clips), meta["clip_start"][-1], out_dir))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("clips", type=Path, nargs="+")
    args = ap.parse_args()
    build(sorted(args.clips), args.out)


if __name__ == "__main__":
    main()

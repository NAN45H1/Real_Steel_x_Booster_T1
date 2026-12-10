"""Rokoko Studio BVH exports (HumanIK skeleton) -> suit takes (.jsonl), so suit_takes.py prepares them like recorded ones.

    python training/studio_bvh_to_take.py exports/*.bvh --out takes/mike    # -> takes/mike/<name>.jsonl
    python training/suit_takes.py prepare takes/mike

Export from Studio with Skeleton options = HumanIK, format BVH. Such a file is in cm, Y-up, at the take's frame
rate (30 fps seen), and its bones carry HumanIK names. Its first frame is the skeleton's bind pose (T-pose at the
origin), not the take: it is left out. Each suit bone is the HumanIK joint at the same place on
the body (the same choice bvh_to_t1.py makes for LAFAN1), written in metres with the frame's time, as
rokoko_to_t1.py record writes a live take. Name held-out takes test_* (suit_takes.py holds those out).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bvh_to_t1 as bt  # noqa: E402
import rokoko_to_t1 as rt  # noqa: E402

HUMANIK_BONES = {"spine": "Spine1", "neck": "Neck"}
for _s, _S in (("left", "Left"), ("right", "Right")):
    HUMANIK_BONES.update({_s + "UpperArm": _S + "Arm", _s + "LowerArm": _S + "ForeArm", _s + "Hand": _S + "Hand",
                          _s + "UpLeg": _S + "UpLeg", _s + "Leg": _S + "Leg", _s + "Foot": _S + "Foot",
                          _s + "Toe": _S + "ToeBase"})


def convert(bvh, out):
    """One BVH -> one .jsonl take. Returns (frames, seconds)."""
    joints, fps = bt.bvh_positions(bvh)
    missing = [j for j in HUMANIK_BONES.values() if j not in joints]
    if missing:
        raise SystemExit("%s has no %s: export it with Skeleton options = HumanIK" % (bvh, ", ".join(missing)))
    n = len(joints["Hips"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for i in range(1, n):   # frame 0 = bind pose
            bones = {b: dict(zip("xyz", (joints[j][i] / 100.0).round(5).tolist())) for b, j in HUMANIK_BONES.items()}
            f.write(json.dumps({"t": round((i - 1) / fps, 4), "actor": Path(bvh).stem, "bones": bones}) + "\n")
    return n - 1, (n - 1) / fps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bvh", nargs="+", help="Studio BVH exports (HumanIK)")
    ap.add_argument("--out", required=True, help="folder for the .jsonl takes")
    args = ap.parse_args(argv)
    for b in args.bvh:
        out = Path(args.out) / (Path(b).stem + ".jsonl")
        n, s = convert(b, out)
        print("%s: %d frames, %.1f s -> %s" % (b, n, s, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

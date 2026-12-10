"""Tests for studio_bvh_to_take.py. Run:  python -m unittest training/test_studio_bvh_to_take.py  (from training/)"""
import json
import tempfile
import unittest
from pathlib import Path

import studio_bvh_to_take as sb

# A HumanIK skeleton as Rokoko Studio exports it (only the joints the converter reads, no rotations needed):
# cm, Y-up, offsets along x as Studio writes them. Frame 0 = bind pose at the origin, frame 1 = moved 30 cm forward.
CHAIN = [("Hips", None, (0, 90, 0)), ("Spine", "Hips", (0, 8, 0)), ("Spine1", "Spine", (7, 0, 0)),
         ("Neck", "Spine1", (30, 0, 0)),
         ("LeftArm", "Spine1", (20, 0, 0)), ("LeftForeArm", "LeftArm", (25, 0, 0)), ("LeftHand", "LeftForeArm", (25, 0, 0)),
         ("RightArm", "Spine1", (20, 0, 0)), ("RightForeArm", "RightArm", (25, 0, 0)),
         ("RightHand", "RightForeArm", (25, 0, 0)),
         ("LeftUpLeg", "Hips", (8, 0, 0)), ("LeftLeg", "LeftUpLeg", (41, 0, 0)), ("LeftFoot", "LeftLeg", (41, 0, 0)),
         ("LeftToeBase", "LeftFoot", (14, 0, 0)),
         ("RightUpLeg", "Hips", (-8, 0, 0)), ("RightLeg", "RightUpLeg", (41, 0, 0)),
         ("RightFoot", "RightLeg", (41, 0, 0)), ("RightToeBase", "RightFoot", (14, 0, 0))]


def write_bvh(path):
    children = {}
    for name, parent, off in CHAIN:
        children.setdefault(parent, []).append((name, off))

    def joint(name, off, depth):
        pad = "  " * depth
        head = "ROOT" if depth == 0 else "JOINT"
        ch = "CHANNELS 6 Xposition Yposition Zposition Yrotation Xrotation Zrotation" if depth == 0 else \
            "CHANNELS 3 Yrotation Xrotation Zrotation"
        out = ["%s%s %s" % (pad, head, name), pad + "{", "%s  OFFSET %g %g %g" % ((pad,) + off), pad + "  " + ch]
        for c, o in children.get(name, []):
            out += joint(c, o, depth + 1)
        return out + [pad + "}"]

    n_chan = 6 + 3 * (len(CHAIN) - 1)
    frames = [[0, 90, 0] + [0] * (n_chan - 3), [0, 90, 30] + [0] * (n_chan - 3)]
    lines = ["HIERARCHY"] + joint("Hips", (0, 90, 0), 0) + ["MOTION", "Frames: 2", "Frame Time: 0.033333"]
    lines += [" ".join(str(x) for x in f) for f in frames]
    Path(path).write_text("\n".join(lines) + "\n")


class ConvertTests(unittest.TestCase):
    def test_bind_pose_dropped_metres_and_bone_names(self):
        with tempfile.TemporaryDirectory() as d:
            bvh, out = Path(d) / "take.bvh", Path(d) / "take.jsonl"
            write_bvh(bvh)
            n, _ = sb.convert(bvh, out)
            rows = [json.loads(x) for x in out.read_text().splitlines()]
            self.assertEqual(n, 1)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["t"], 0.0)
            self.assertEqual(set(rows[0]["bones"]), set(sb.rt.BONES))
            hip = rows[0]["bones"]["leftUpLeg"]
            self.assertAlmostEqual(hip["z"], 0.3)      # the moved frame, in metres
            self.assertAlmostEqual(hip["y"], 0.9)
            toe = rows[0]["bones"]["leftToe"]
            self.assertAlmostEqual(toe["x"], 1.04)     # 8 + 41 + 41 + 14 cm along x


if __name__ == "__main__":
    unittest.main()

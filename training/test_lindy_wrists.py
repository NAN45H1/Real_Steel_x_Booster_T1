"""Tests for lindy_wrists.py: the wrist angles come back from a synthetic suit frame made from a known robot pose.

    python -m unittest training/test_lindy_wrists.py      (needs MuJoCo and Mike's wrist STLs, as lindy_arm_model.py)
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mujoco  # noqa: E402

import lindy_arm_model  # noqa: E402
import lindy_wrists  # noqa: E402
import rokoko_to_t1 as rt  # noqa: E402

TO_ROK = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)   # z-up (X, Y, Z) -> Rokoko (Y, Z, X)


def matrix_quat(r):
    """(w, x, y, z) of a rotation matrix."""
    w = np.sqrt(max(0.0, 1 + np.trace(r))) / 2
    if w > 1e-3:
        return np.array([w, (r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(r)))
    j, k = (i + 1) % 3, (i + 2) % 3
    v = np.zeros(3)
    v[i] = np.sqrt(max(0.0, 1 + r[i, i] - r[j, j] - r[k, k])) / 2
    v[j] = (r[j, i] + r[i, j]) / (4 * v[i])
    v[k] = (r[k, i] + r[i, k]) / (4 * v[i])
    return np.array([(r[k, j] - r[j, k]) / (4 * v[i]), *v])


# a person standing straight, facing +x, in z-up metres: chest frame = identity
BODY = {"spine": (0, 0, 1.0), "neck": (0, 0, 1.5), "leftUpperArm": (0, 0.2, 1.4), "rightUpperArm": (0, -0.2, 1.4),
        "leftLowerArm": (0, 0.25, 1.1), "rightLowerArm": (0, -0.25, 1.1), "leftHand": (0, 0.25, 0.85),
        "rightHand": (0, -0.25, 0.85), "leftUpLeg": (0, 0.1, 0.9), "rightUpLeg": (0, -0.1, 0.9),
        "leftLeg": (0, 0.1, 0.5), "rightLeg": (0, -0.1, 0.5), "leftFoot": (0, 0.1, 0.1), "rightFoot": (0, -0.1, 0.1),
        "leftToe": (0.15, 0.1, 0.05), "rightToe": (0.15, -0.1, 0.05)}
CAL_FINGERS, CAL_PALM = {"left": (0, 0, -1), "right": (0, 0, -1)}, {"left": (0, -1, 0), "right": (0, 1, 0)}


def rokoko_pos():
    return {b: TO_ROK @ np.asarray(BODY.get(b, (0, 0, 1)), float) for b in rt.BONES}


class WristRetargeting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p27, _ = lindy_arm_model.write_models()
        cls.m = mujoco.MjModel.from_xml_path(str(p27))
        cls.d = mujoco.MjData(cls.m)
        cls.wr = lindy_wrists.WristRetargeter(rokoko_pos(), {h: (1, 0, 0, 0) for h in lindy_wrists.HANDS})

    def _hand_frames(self, joints, wrists):
        """Robot pose -> each hand's fingers and palm directions in the trunk frame (trunk = world here)."""
        self.d.qpos[:] = 0
        self.d.qpos[3] = 1
        for n, v in list(joints.items()) + list(zip(lindy_wrists.WristRetargeter.wrist_names(), wrists)):
            self.d.qpos[self.m.joint(n).qposadr[0]] = v
        mujoco.mj_kinematics(self.m, self.d)
        out = {}
        for side, s in (("left", 1), ("right", -1)):
            r = self.d.xmat[self.m.body(side + "_inspire_hand").id].reshape(3, 3)
            out[side] = (r @ [0, s, 0], r @ [1, 0, 0])
        return out

    def _suit_rotations(self, frames):
        """Hand rotations (Rokoko world, w x y z) that turn the calibration hand onto `frames`."""
        rot = {}
        for side, (d, p) in frames.items():
            f0, p0 = np.asarray(CAL_FINGERS[side], float), np.asarray(CAL_PALM[side], float)
            turn = np.stack([d, p, np.cross(d, p)], 1) @ np.stack([f0, p0, np.cross(f0, p0)], 1).T
            rot[side + "Hand"] = matrix_quat(TO_ROK @ turn @ TO_ROK.T)
        return rot

    def test_recovers_wrist_angles_for_many_arm_poses(self):
        rng = np.random.default_rng(0)
        arm = ["%s_%s_joint" % (s, j) for s in ("left", "right")
               for j in ("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw")]
        for _ in range(50):
            joints = {n: rng.uniform(*self.m.joint(n).range) * 0.7 for n in arm}
            wrists = rng.uniform(self.wr.lo, self.wr.hi) * 0.9
            got = self.wr(rokoko_pos(), self._suit_rotations(self._hand_frames(joints, wrists)), joints)
            np.testing.assert_allclose(got, wrists, atol=1e-6)

    def test_out_of_range_is_clipped(self):
        joints = {}
        frames = self._hand_frames(joints, [0, 0, 0, 0])
        # turn the left hand a half turn about its fingers: roll far past its range
        d, p = frames["left"]
        frames["left"] = (d, -p)
        got = self.wr(rokoko_pos(), self._suit_rotations(frames), joints)
        self.assertAlmostEqual(abs(got[0]), self.wr.hi[0], places=6)


if __name__ == "__main__":
    unittest.main()

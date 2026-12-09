"""Both-glove -> both-hand mapping and the MuJoCo preview."""
import os
import tempfile
import unittest

import lindy_hands as lh


class BothHandsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cal = os.path.join(self.tmp.name, "cal.json")

    def tearDown(self):
        self.tmp.cleanup()

    def hands(self):
        return lh.BothHands(self.cal, smoothing=0.0)

    def test_open_and_fist_per_side(self):
        out = self.hands().update(lh.glove_frame({"left": [0] * 6, "right": [1] * 6}))
        self.assertEqual(out["left"], [1000] * 6)
        self.assertEqual(out["right"], [0] * 6)

    def test_each_dof_moves_only_itself(self):
        for i in range(6):
            c = [0.0] * 6
            c[i] = 0.5
            out = self.hands().update(lh.glove_frame({"left": c, "right": c}))
            for side in lh.SIDES:
                for j, v in enumerate(out[side]):
                    self.assertAlmostEqual(v, 500 if i == j else 1000, delta=15, msg=(side, i, j))

    def test_missing_glove_is_none(self):
        out = self.hands().update(lh.glove_frame({"right": [0.3] * 6}))
        self.assertIsNone(out["left"])
        self.assertIsNotNone(out["right"])

    def test_calibration_rescales_and_persists(self):
        h = self.hands()
        h.update(lh.glove_frame({"left": [0.1] * 6, "right": [0.1] * 6}))
        h.calibrate("open")
        h.update(lh.glove_frame({"left": [0.6] * 6, "right": [0.6] * 6}))
        self.assertEqual(h.calibrate("closed"), ["left", "right"])
        again = self.hands()  # loads the saved file
        out = again.update(lh.glove_frame({"left": [0.6] * 6, "right": [0.1] * 6}))
        self.assertEqual(out["left"], [0] * 6)
        self.assertEqual(out["right"], [1000] * 6)

    def test_calibrate_without_glove_fails(self):
        with self.assertRaises(RuntimeError):
            self.hands().calibrate("open")

    def test_smoothing(self):
        h = lh.BothHands(self.cal, smoothing=0.5)
        h.update(lh.glove_frame({"left": [0] * 6, "right": [0] * 6}))
        out = h.update(lh.glove_frame({"left": [1] * 6, "right": [1] * 6}))
        self.assertEqual(out["left"], [500] * 6)

    def test_demo_stays_in_range(self):
        h = self.hands()
        for k in range(120):
            out = h.update(lh.glove_frame(lh.demo_curls(k / 10)))
            for side in lh.SIDES:
                self.assertTrue(all(0 <= v <= 1000 for v in out[side]))


class PreviewTests(unittest.TestCase):
    """Downloads Inspire's hand model once (network + trimesh) into the cache."""

    def test_targets_set_joint_angles(self):
        p = lh.HandPreview()
        p.set({"left": [0] * 6, "right": None})
        q, adr = p.data.qpos, p.adr
        self.assertAlmostEqual(q[adr("left_index_proximal_joint")], lh.FINGER_MAX)
        self.assertAlmostEqual(q[adr("left_thumb_proximal_yaw_joint")], lh.THUMB_YAW_MAX)
        self.assertAlmostEqual(q[adr("left_thumb_proximal_pitch_joint")], lh.THUMB_PITCH_MAX)
        self.assertEqual(q[adr("right_index_proximal_joint")], 0.0)
        for i in range(p.model.njnt):  # every pose stays inside the URDF's joint limits
            lo, hi = p.model.jnt_range[i]
            self.assertTrue(lo - 1e-3 <= q[p.model.jnt_qposadr[i]] <= hi + 1e-3, p.model.joint(i).name)


if __name__ == "__main__":
    unittest.main()

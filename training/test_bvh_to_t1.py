"""bvh_to_t1.py: BVH forward kinematics and the standing-frame pick. No mocap download needed."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bvh_to_t1 as b  # noqa: E402

BVH = """HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
  JOINT Thigh
  {
    OFFSET 10 0 0
    CHANNELS 3 Zrotation Yrotation Xrotation
    End Site
    {
      OFFSET 0 0 0
    }
  }
  JOINT Chest
  {
    OFFSET 0 20 0
    CHANNELS 3 Zrotation Yrotation Xrotation
    JOINT Head
    {
      OFFSET 0 5 0
      CHANNELS 3 Zrotation Yrotation Xrotation
      End Site
      {
        OFFSET 0 1 0
      }
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.033333
1 2 3 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 90 0 0 0 0 0 0 0 0 0 0 0
"""


class BvhForwardKinematics(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "t.bvh"
        self.path.write_text(BVH)

    def test_hierarchy(self):
        names, parents, offsets, channels, dt, data = b.parse_bvh(self.path)
        self.assertEqual(names, ["Hips", "Thigh", "Chest", "Head"])
        self.assertEqual(parents, [-1, 0, 0, 2])   # End Sites do not confuse the parent stack
        self.assertEqual(data.shape, (2, 15))
        self.assertAlmostEqual(1 / dt, 30.0, places=2)

    def test_positions(self):
        pos, fps = b.bvh_positions(self.path)
        np.testing.assert_allclose(pos["Head"][0], [1, 27, 3], atol=1e-9)
        np.testing.assert_allclose(pos["Thigh"][0], [11, 2, 3], atol=1e-9)
        # root turned 90 deg about Z: its +x child moves to +y, its +y child to -x
        np.testing.assert_allclose(pos["Thigh"][1], [0, 10, 0], atol=1e-9)
        np.testing.assert_allclose(pos["Head"][1], [-25, 0, 0], atol=1e-9)

    def test_lafan1_names_cover_every_suit_bone(self):
        import rokoko_to_t1 as rt
        self.assertEqual(set(b.LAFAN1_BONES), set(rt.BONES))


if __name__ == "__main__":
    unittest.main()

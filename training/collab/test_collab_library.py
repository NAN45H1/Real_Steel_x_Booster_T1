"""Tests for collab_library.py (numpy only):

    python -m unittest training/collab/test_collab_library.py
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collab_library  # noqa: E402


def write_clip(d: Path, frames: int, size: float, b_frames: int | None = None) -> Path:
    d.mkdir()
    def motion(n):
        return dict(fps=np.array(50), joint_pos=np.full((n, 23), size), joint_vel=np.zeros((n, 23)),
                    body_pos_w=np.zeros((n, 5, 3)), body_quat_w=np.zeros((n, 5, 4)),
                    body_lin_vel_w=np.zeros((n, 5, 3)), body_ang_vel_w=np.zeros((n, 5, 3)))
    np.savez(d / "a.npz", **motion(frames))
    np.savez(d / "b.npz", **motion(b_frames or frames))
    np.savez(d / "object.npz", fps=np.array(50), pos_w=np.zeros((frames, 3)), quat_w=np.zeros((frames, 4)),
             lin_vel_w=np.zeros((frames, 3)), ang_vel_w=np.zeros((frames, 3)),
             contact=np.ones((frames, 4), dtype=bool), size=np.array([size] * 3))
    return d


class TestLibrary(unittest.TestCase):
    def test_join(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            clips = [write_clip(t / "c1", 10, 0.3), write_clip(t / "c2", 7, 0.5)]
            collab_library.build(clips, t / "lib")
            a, o = np.load(t / "lib" / "a.npz"), np.load(t / "lib" / "object.npz")
            self.assertEqual(a["clip_start"].tolist(), [0, 10, 17])
            self.assertEqual(a["joint_pos"].shape, (17, 23))
            self.assertEqual(a["joint_pos"][10, 0], 0.5)
            self.assertEqual(o["size"].shape, (2, 3))
            self.assertEqual(o["contact"].shape, (17, 4))
            self.assertEqual(a["clip_names"].tolist(), ["c1", "c2"])

    def test_length_mismatch(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            with self.assertRaises(ValueError):
                collab_library.build([write_clip(t / "c1", 10, 0.3, b_frames=9)], t / "lib")


if __name__ == "__main__":
    unittest.main()

"""Tests for suit_takes.py. Run:  python -m unittest training/test_suit_takes.py  (from training/)

The take is test_rokoko_to_t1's fake: Booster's T1 dance blown up to human size as a Rokoko take, its first pose
held still for 1 s. Then it is broken the ways a real suit take breaks (stream drop-out, teleporting bone) to check the checks.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import rokoko_to_t1 as rt
import suit_takes as st
import test_rokoko_to_t1 as tr


def rewrite(path, edit):
    """Apply edit(i, row) -> row or None (drop) to every frame of a take."""
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    out = [r for r in (edit(i, r) for i, r in enumerate(rows)) if r is not None]
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in out))


class HumanSideTests(unittest.TestCase):
    def test_gaps_split_the_take(self):
        t = np.r_[np.arange(0, 2, 0.02), np.arange(3, 5, 0.02)]
        self.assertEqual(st.split_at_gaps(t), [(0, 100), (100, 200)])

    def test_bad_frames_and_margins(self):
        n = 200
        pos = {b: np.tile([float(i), 1.0, 0.0], (n, 1)) * 0.1 for i, b in enumerate(rt.BONES)}
        bad, why = st.bad_frames(pos)
        self.assertFalse(bad.any(), why)
        pos["leftHand"] = pos["leftHand"].copy()
        pos["leftHand"][120] += (1.0, 0.0, 0.0)   # 1 m in one frame: teleport (and a stretched forearm)
        pos["spine"] = pos["spine"].copy()
        pos["spine"][40] = np.nan
        bad, why = st.bad_frames(pos)
        self.assertEqual(set(np.flatnonzero(bad)), {40, 120, 121})
        self.assertIn("teleport", why)
        self.assertIn("missing", why)
        parts = st.clean_parts(bad, min_frames=20)
        self.assertEqual(parts, [(0, 30), (51, 110), (132, 200)])   # 10 frames (0.2 s) cut next to each bad one

    def test_standing_start(self):
        n = 100
        still = {b: np.zeros((n, 3)) for b in rt.BONES}
        self.assertTrue(st.starts_standing(still))
        moving = {b: v.copy() for b, v in still.items()}
        moving["leftHand"][10:, 0] = np.arange(n - 10) * 0.02   # 1 m/s from 0.2 s
        self.assertFalse(st.starts_standing(moving))


class RobotSideTests(unittest.TestCase):
    def test_turned_round_shoulder_is_caught(self):
        rows = np.zeros((3, 30))
        rows[:, 7:][:, rt.ARMS["left"]] = [(0.2, -1.35, 0.0, -0.5), (-np.pi, 1.57, 0.0, -0.5), (-np.pi, 0.0, 0.0, -0.5)]
        # natural arm down / same arm down turned round / arm straight up (legit pitch -pi)
        np.testing.assert_array_equal(st.arm_flipped(rows), [False, True, False])


@unittest.skipUnless(tr.HAVE_MODEL, "needs the T1 model: python training/setup_env.py sim")
class PrepareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = rt.T1()
        cls.dance = np.loadtxt(tr.DANCE, delimiter=",")[:600]   # 12 s

    def take(self, d, name):
        path = Path(d) / (name + ".jsonl")
        held = np.r_[np.repeat(self.dance[:1], rt.FPS, axis=0), self.dance]   # its first pose held 1 s, then it
        tr.fake_take(path, held, self.robot, stand_seconds=0.0)
        return path

    def test_clean_take_gives_pieces_and_a_full_live_take(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.take(d, "dance")
            kept, lines, live = st.prepare_take(path, self.robot, "mike")
            self.assertEqual([k for k, _ in kept], ["mike_dance_00_000"], lines)
            self.assertEqual(live, 650)
            self.assertFalse(st.arm_flipped(kept[0][1]).any())

    def test_dropout_and_glitch_are_cut_out(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.take(d, "dance")
            rewrite(path, lambda i, r: None if 300 <= i < 330 else r)   # 0.6 s with no stream
            def glitch(i, r):
                if i == 500:
                    r["bones"]["rightHand"]["x"] += 2.0
                return r
            rewrite(path, glitch)
            kept, lines, live = st.prepare_take(path, self.robot, "mike")
            self.assertIn("  stream dropped out 1 times", lines)
            self.assertTrue(any("teleport" in x for x in lines), lines)
            self.assertEqual(live, 300)    # the live exam take stops where the stream first broke
            for _, rows in kept:
                self.assertLessEqual(len(rows), 500)
                self.assertGreaterEqual(len(rows), 150)


if __name__ == "__main__":
    unittest.main()

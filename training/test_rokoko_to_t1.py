"""Tests for rokoko_to_t1.py. Run:  python -m unittest discover -s training

The round-trip test makes a fake suit take out of Booster's own T1 dance: the T1 is posed frame by
frame, its joints become "bones", it is scaled up to human size and written in Rokoko's Y-up,
left-handed world. Retargeting that take should give back the dance. Needs `setup_env.py sim`.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import rokoko_to_t1 as rt

DANCE = rt.REPO / "external" / "booster_assets" / "motions" / "T1" / "t1_dance.csv"
try:
    import mujoco  # noqa: F401  (only checking it's installed)
    HAVE_MODEL = rt.MODEL.is_file() and DANCE.is_file()
except ImportError:
    HAVE_MODEL = False

HUMAN_SCALE = 1.45  # a T1 blown up to about 1.75 m
HAND_POINT = 0.216  # m along the T1 forearm to the centre of its hand ball


def robot_bones(robot, qpos):
    """The T1's own points under Rokoko's bone names, in robot axes."""
    robot.d.qpos[:] = qpos
    robot._fk()
    p = robot.point
    bones = {"spine": p("waist_yaw_link", (0, 0, 0.1)), "neck": p("trunk", (0, 0, 0.3))}
    for side, s in (("left", 1), ("right", -1)):
        bones.update({side + "UpLeg": p(side + "_hip_pitch_link"), side + "Leg": p(side + "_knee_pitch_link"),
                      side + "Foot": p(side + "_ankle_roll_link"),
                      side + "Toe": p(side + "_ankle_roll_link", (0.12, 0, -0.03)),
                      side + "UpperArm": p(side + "_shoulder_roll_link"),
                      side + "LowerArm": p(side + "_elbow_yaw_link"),
                      side + "Hand": p(side + "_elbow_yaw_link", (0, s * HAND_POINT, 0))})
    return bones


def unity_world(v, yaw=0.7, offset=(1.0, 0.0, -2.0)):
    """Robot axes (x forward, y left, z up) -> Rokoko's left-handed Y-up world (X right, Y up, Z forward),
    turned and moved so the retargeter can't rely on the person starting at the origin facing one way."""
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = c * v[0] - s * v[1], s * v[0] + c * v[1]
    return {"x": -y + offset[0], "y": v[2] + offset[1], "z": x + offset[2]}


def qpos_from_row(r):
    return np.concatenate([r[0:3], r[[6, 3, 4, 5]], r[7:]])


def fake_take(path, rows, robot, stand_seconds=1.0):
    """Standing still for stand_seconds, then the given T1 CSV rows, as a recorded Rokoko take."""
    stand = np.concatenate([[0, 0, 0.68, 1, 0, 0, 0], robot.stand])
    stand[7 + rt.JOINTS.index("left_ankle_pitch_joint")] = stand[7 + rt.JOINTS.index("right_ankle_pitch_joint")] = -0.2  # feet flat
    frames = [stand] * int(stand_seconds * rt.FPS) + [qpos_from_row(r) for r in rows]
    rng = np.random.default_rng(0)
    with open(path, "w") as f:
        for i, q in enumerate(frames):
            bones = {b: unity_world(v * HUMAN_SCALE) for b, v in robot_bones(robot, q).items()}
            t = i / rt.FPS + rng.uniform(-0.003, 0.003)  # receive-time jitter
            f.write(json.dumps({"t": t, "actor": "fake", "bones": bones}) + "\n")
    return len(frames) - len(rows)


class HumanSideTests(unittest.TestCase):
    def test_resample_is_steady(self):
        t = np.array([0.0, 0.013, 0.031, 0.05])
        pos = {b: np.outer(t, [1.0, 2.0, 3.0]) for b in rt.BONES}
        out = rt.resample(t, pos, fps=100)
        self.assertEqual(len(out["neck"]), 6)
        np.testing.assert_allclose(out["neck"][:, 1], np.arange(6) * 0.02, atol=1e-12)

    def test_gap_in_stream_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "take.jsonl"
            bones = {b: {"x": 0, "y": 0, "z": 0} for b in rt.BONES}
            path.write_text("".join(json.dumps({"t": t, "bones": bones}) + "\n" for t in (0.0, 0.02, 0.5)))
            with self.assertRaises(SystemExit):
                rt.load_take(path)

    def test_find_actor_needs_every_bone(self):
        body = {b: {"position": {"x": 0, "y": 0, "z": 0}} for b in rt.BONES}
        frame = {"scene": {"actors": [{"name": "gloves only", "body": {"leftHand": {}}},
                                      {"name": "suit", "body": body}]}}
        self.assertEqual(rt.find_actor(frame)[0], "suit")
        self.assertEqual(rt.find_actor(frame, "gloves only"), (None, None))

    def test_both_world_handednesses_give_the_same_robot_axes(self):
        # A person standing at (1, -2) in robot axes, facing 30 degrees left of +x.
        person = {"spine": (0, 0, 1.1), "neck": (0, 0, 1.5)}
        for side, y in (("left", 1), ("right", -1)):
            person.update({side + "UpperArm": (0, 0.2 * y, 1.45), side + "LowerArm": (0, 0.22 * y, 1.15),
                           side + "Hand": (0, 0.22 * y, 0.9), side + "UpLeg": (0, 0.1 * y, 0.95),
                           side + "Leg": (0, 0.1 * y, 0.5), side + "Foot": (0, 0.1 * y, 0.08),
                           side + "Toe": (0.15, 0.1 * y, 0.02)})
        c, s = np.cos(0.5), np.sin(0.5)
        placed = {b: np.array([[c * x - s * y + 1, s * x + c * y - 2, z]]) for b, (x, y, z) in person.items()}
        left_handed = {b: np.stack([-v[:, 1], v[:, 2], v[:, 0]], 1) for b, v in placed.items()}   # X right, Y up, Z fwd
        right_handed = {b: np.stack([v[:, 1], v[:, 2], v[:, 0]], 1) for b, v in placed.items()}   # X left, Y up, Z fwd
        for world in (left_handed, right_handed):
            out = rt.to_robot_axes(world)
            for b, p in person.items():
                np.testing.assert_allclose(out[b][0], p, atol=1e-9, err_msg=b)


@unittest.skipUnless(HAVE_MODEL, "needs  python training/setup_env.py sim")
class RoundTripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = rt.T1()
        cls.dance = np.loadtxt(DANCE, delimiter=",")  # all 33 s
        with tempfile.TemporaryDirectory() as d:
            take = Path(d) / "dance.jsonl"
            cls.lead = fake_take(take, cls.dance, cls.robot)
            t, pos = rt.load_take(take)
            rows, cls.scale = rt.retarget(rt.resample(t, pos), cls.robot)
        cls.out = rows[cls.lead:cls.lead + len(cls.dance)]

    def test_shape_and_scale(self):
        self.assertEqual(self.out.shape, (len(self.dance), 30))
        self.assertAlmostEqual(self.scale, 1 / HUMAN_SCALE, places=3)

    def test_waist_and_leg_joints_come_back(self):
        # Head and ankle roll aren't retargeted (see the module's GUESSES); arms are checked by direction.
        err = np.abs(self.out[:, 7:] - self.dance[:, 7:])
        legs = [i for i, j in enumerate(rt.JOINTS) if i >= 10 and "ankle_roll" not in j]
        report = ", ".join("%s %.3f/%.3f" % (rt.JOINTS[i], err[:, i].mean(), err[:, i].max()) for i in legs)
        self.assertLess(err[:, legs].mean(axis=0).max(), 0.03, report)
        self.assertLess(err[:, legs].max(), 0.2, report)

    def arm_directions(self, row):
        b = robot_bones(self.robot, qpos_from_row(row))
        trunk = self.robot.d.xmat[self.robot.body["trunk"]].reshape(3, 3)
        d = lambda a, c: trunk.T @ (b[c] - b[a]) / np.linalg.norm(b[c] - b[a])
        return np.array([d(s + "UpperArm", s + "LowerArm") for s in ("left", "right")]
                        + [d(s + "LowerArm", s + "Hand") for s in ("left", "right")])

    def test_arms_point_the_same_way(self):
        # Booster's dance bends the elbows past T1_23dof's limits in about half its frames; there the
        # arm can't match, so compare only the frames the T1 can actually reach.
        q = self.dance[:, 7:]
        reachable = ~((q < self.robot.lo - 1e-3) | (q > self.robot.hi + 1e-3))[:, 2:10].any(axis=1)
        self.assertGreater(reachable.sum(), 500)
        deg = np.array([np.degrees(np.arccos(np.clip((self.arm_directions(a) * self.arm_directions(b)).sum(1), -1, 1)))
                        for a, b in zip(self.out[reachable], self.dance[reachable])])
        self.assertLess(deg.mean(axis=0).max(), 3.0, deg.mean(axis=0))

    def test_joints_never_jump(self):
        step = np.abs(np.diff(self.out[:, 7:], axis=0)).max()
        self.assertLessEqual(step, rt.MAX_JOINT_SPEED / rt.FPS + 1e-6)

    def test_trunk_height_and_tilt_come_back(self):
        # The dance's own floor is a little different from ours, so compare the motion, not the offset.
        dz = self.out[:, 2] - self.dance[:, 2]
        self.assertLess(np.abs(dz - dz.mean()).max(), 0.03)
        tilt = lambda q: np.arccos(np.clip(1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2), -1, 1))  # trunk z vs world z
        self.assertLess(np.abs(tilt(self.out[:, 3:7]) - tilt(self.dance[:, 3:7])).max(), 0.1)

    def test_feet_stay_on_or_above_the_floor(self):
        lowest = [self.robot.lowest_sole(qpos_from_row(r)) for r in self.out]
        self.assertGreaterEqual(min(lowest), -1e-6)
        self.assertLess(min(lowest), 1e-3)

    def test_joints_inside_limits(self):
        q = self.out[:, 7:]
        self.assertTrue(np.all(q >= self.robot.lo - 1e-9) and np.all(q <= self.robot.hi + 1e-9))


if __name__ == "__main__":
    unittest.main()

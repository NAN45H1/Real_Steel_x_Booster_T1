"""Tests for rokoko_sdk_stream.py (Rokoko Device SDK -> Studio-format stream). No suit or driver needed:

    python -m unittest training/test_rokoko_sdk_stream.py

A fake SDK driver serves RGMP frames over TCP; a fake suit has every sensor mounted at a random angle and
the operator facing a random compass heading, so the solver must not depend on either.
"""
import json
import socket
import struct
import sys
import threading
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rokoko_sdk_stream as sdk  # noqa: E402
import rokoko_to_t1 as rt  # noqa: E402

ALL_SENSORS = ["head_sensor"] + ["%s_%s_sensor" % (side, part) for side in ("left", "right")
                                 for part in ("hip", "upper_leg", "lower_leg", "foot", "lower_back", "shoulder",
                                              "upper_arm", "lower_arm", "hand")]
HEIGHT = 1.8


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def matrix_to_quat(r):
    """x y z w (r is a proper rotation)."""
    w = np.sqrt(max(0.0, 1 + np.trace(r))) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    return np.array([x, y, z, w])


def random_rotation(rng):
    q = rng.normal(size=4)
    return sdk.quat_to_matrix(q / np.linalg.norm(q))


class FakeSuit:
    """Sensor quaternions (LTP_NED) for poses given as body-axes rotations of body parts."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.mount = {s: random_rotation(rng) for s in ALL_SENSORS}
        heading = rot("z", rng.uniform(-180, 180))
        # Body axes (forward, left, up) as rows, in NED (x north, y east, z down).
        self.axes = np.diag([1.0, -1.0, -1.0]) @ heading

    def frame(self, pose=None):
        pose = pose or {}
        out = {}
        for s in ALL_SENSORS:
            segment = next((k for k, v in sdk.SEGMENTS.items() if s in v), None)
            body = pose.get(segment, np.eye(3))
            out[s] = matrix_to_quat(self.axes.T @ body @ self.axes @ self.mount[s])
        return out


ARMS_FORWARD = {"left_upper_arm": rot("y", -90), "right_upper_arm": rot("y", -90)}


def solver_for(suit):
    stand = sdk.sensor_rotations([suit.frame()])
    arms = sdk.sensor_rotations([suit.frame(ARMS_FORWARD)])
    return sdk.BodySolver(stand, arms, HEIGHT)


class Solver(unittest.TestCase):
    def test_heading_found_whatever_the_mounting(self):
        for seed in range(5):
            suit = FakeSuit(seed)
            np.testing.assert_allclose(solver_for(suit).axes, suit.axes, atol=1e-9)

    def test_standing(self):
        bones = solver_for(FakeSuit())(FakeSuit().frame())
        L = {k: v * HEIGHT for k, v in sdk.RATIO.items()}
        for side, sign in (("left", 1), ("right", -1)):
            np.testing.assert_allclose(bones[side + "Foot"][2], L["ankle_height"], atol=1e-9)
            self.assertGreater(bones[side + "Toe"][0], bones[side + "Foot"][0])           # toes forward
            self.assertGreater(sign * bones[side + "UpperArm"][1], 0.1)                  # arms on their side
            np.testing.assert_allclose(bones[side + "Hand"][:2], bones[side + "UpperArm"][:2], atol=1e-9)
        self.assertAlmostEqual(bones["leftUpLeg"][2], L["ankle_height"] + L["thigh"] + L["shank"])

    def test_pointing_forward_and_bending_elbow_up(self):
        suit = FakeSuit(3)
        solver = solver_for(suit)
        bones = solver(suit.frame({"left_upper_arm": rot("y", -90), "left_lower_arm": rot("y", 180)}))
        shoulder, elbow, hand = bones["leftUpperArm"], bones["leftLowerArm"], bones["leftHand"]
        np.testing.assert_allclose(elbow - shoulder, [HEIGHT * sdk.RATIO["upper_arm"], 0, 0], atol=1e-9)
        np.testing.assert_allclose(hand - elbow, [0, 0, HEIGHT * sdk.RATIO["forearm"]], atol=1e-9)

    def test_stance_foot_stays_put(self):
        suit = FakeSuit(1)
        solver = solver_for(suit)
        solver(suit.frame())
        lift_left = {"left_upper_leg": rot("y", -60), "left_lower_leg": rot("y", 60)}
        bones = solver(suit.frame(lift_left))
        np.testing.assert_allclose(bones["rightFoot"][2], HEIGHT * sdk.RATIO["ankle_height"], atol=1e-9)
        self.assertGreater(bones["leftFoot"][2], bones["rightFoot"][2] + 0.05)

    def test_arms_not_raised_fails(self):
        suit = FakeSuit()
        stand = sdk.sensor_rotations([suit.frame()])
        with self.assertRaises(RuntimeError):
            sdk.BodySolver(stand, stand, HEIGHT)


class StudioFormat(unittest.TestCase):
    def test_retargeter_reads_it_back(self):
        suit = FakeSuit(2)
        bones = solver_for(suit)(suit.frame())
        name, body = rt.find_actor(rt.decode(sdk.studio_packet(bones)))
        self.assertEqual(name, sdk.ACTOR)
        pos = {b: np.array([[body[b]["position"][k] for k in "xyz"]]) for b in rt.BONES}
        back = rt.to_robot_axes(pos)
        pelvis = (bones["leftUpLeg"] + bones["rightUpLeg"]) / 2
        for b in rt.BONES:  # to_robot_axes only moves the pelvis over the origin; the axes are ours again
            np.testing.assert_allclose(back[b][0], bones[b] - [pelvis[0], pelvis[1], 0], atol=1e-6)


try:
    import live_suit
    RETARGETER = rt.MODEL.exists()
except ImportError:
    RETARGETER = False


@unittest.skipUnless(RETARGETER, "needs MuJoCo and external/booster_assets (python training/setup_env.py sim)")
class IntoTheRetargeter(unittest.TestCase):
    """The SDK stream through live_suit's retargeter, the same one lindy_live.py runs."""

    def run_pose(self, pose):
        suit = FakeSuit(6)
        solver = solver_for(suit)

        def studio(bones):
            _, body = rt.find_actor(rt.decode(sdk.studio_packet(bones)))
            return {b: tuple(body[b]["position"][k] for k in "xyz") for b in rt.BONES}

        calibration = [studio(solver(suit.frame())) for _ in range(5)]
        retarget = live_suit.LiveRetargeter({b: [f[b] for f in calibration] for b in rt.BONES})
        for _ in range(60):  # the retargeter caps joint speed: give it time to get there
            q = retarget(studio(solver(suit.frame(pose))))
        return dict(zip(rt.JOINTS, q[7:]))

    def test_left_arm_forward_right_arm_out(self):
        q = self.run_pose({"left_upper_arm": rot("y", -90), "right_upper_arm": rot("x", -60)})
        self.assertAlmostEqual(q["left_shoulder_pitch_joint"], -np.pi / 2, delta=0.05)
        self.assertAlmostEqual(q["right_shoulder_roll_joint"], np.pi / 2 - np.pi / 3, delta=0.05)

    def test_squat(self):
        bend = {"pelvis": rot("y", 30), "lower_spine": rot("y", 30), "chest": rot("y", 30),
                "left_upper_leg": rot("y", -80), "right_upper_leg": rot("y", -80)}
        q = self.run_pose(bend)
        for side in ("left", "right"):
            self.assertGreater(q[side + "_knee_pitch_joint"], 1.2)
            self.assertLess(q[side + "_hip_pitch_joint"], -1.5)


def definition(device_id, device_type, sensors):
    streams = [{"data_type": "UINT32", "measure_type": "STATUS_FLAGS", "target_frame": sensors[0],
                "bit_mapping": {"valid_data": 0}}]
    for s in sensors:
        streams.append({"data_type": "FLOAT[4]", "measure_type": "ORIENTATION", "target_frame": s,
                        "reference_frame": "LTP_NED"})
        streams.append({"data_type": "FLOAT[3]", "measure_type": "ANGULAR_VELOCITY", "target_frame": s})
    return {"protocol_name": "RGMP", "protocol_version": "2.0.0", "device_id": device_id,
            "device_type": device_type, "timestamp_epoch": "device_boot", "static_data": [],
            "groups": [{"name": "default", "expected_rate_hz": 100, "streams": streams}]}


def frame(kind, payload):
    return struct.pack("<II", kind, len(payload)) + payload


def data(device_id, t, sensors, quats):
    values = [1]
    for s in sensors:
        values += list(quats[s]) + [0.0, 0.0, 0.0]
    body = struct.pack("<IIQ", device_id, 0, t) + struct.pack("<I" + "4f3f" * len(sensors), *values)
    return frame(sdk.DATA_FRAME, body)


class Rgmp(unittest.TestCase):
    def test_reads_suit_skips_gloves_and_stops_on_disconnect(self):
        suit = FakeSuit(4)
        quats = suit.frame()
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)

        def driver():
            conn, _ = server.accept()
            glove = ["left_hand_sensor"]
            conn.sendall(frame(sdk.STREAM_DEFINITION, json.dumps(definition(7, "Smartgloves", glove)).encode()))
            conn.sendall(frame(sdk.STREAM_DEFINITION, json.dumps(definition(5, "Smartsuit Pro II", ALL_SENSORS)).encode()))
            conn.sendall(data(7, 1, glove, quats))
            conn.sendall(data(5, 2, ALL_SENSORS, quats))
            conn.sendall(frame(sdk.DEVICE_DISCONNECT, struct.pack("<I", 5)))
            conn.close()

        threading.Thread(target=driver, daemon=True).start()
        reader = sdk.SuitReader(*server.getsockname())
        got = reader.next()
        self.assertEqual(set(got), set(ALL_SENSORS))
        for s in ALL_SENSORS:
            np.testing.assert_allclose(got[s], quats[s], atol=1e-6)
        with self.assertRaises(ConnectionError):
            reader.next()
        reader.close()
        server.close()

    def test_bad_sensor_reading_is_replaced_by_the_last_good_one(self):
        suit = FakeSuit(4)
        good, later = suit.frame(), suit.frame(ARMS_FORWARD)
        broken = dict(later, left_lower_arm_sensor=np.full(4, np.nan), left_upper_arm_sensor=np.zeros(4))
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)

        def driver():
            conn, _ = server.accept()
            conn.sendall(frame(sdk.STREAM_DEFINITION, json.dumps(definition(5, "Smartsuit Pro II", ALL_SENSORS)).encode()))
            conn.sendall(data(5, 1, ALL_SENSORS, dict(good, head_sensor=np.full(4, np.nan))))  # nothing good yet: skipped
            conn.sendall(data(5, 2, ALL_SENSORS, good))
            conn.sendall(data(5, 3, ALL_SENSORS, broken))
            conn.close()

        threading.Thread(target=driver, daemon=True).start()
        reader = sdk.SuitReader(*server.getsockname())
        first = reader.next()
        np.testing.assert_allclose(first["head_sensor"], good["head_sensor"], atol=1e-6)
        second = reader.next()
        np.testing.assert_allclose(second["left_lower_arm_sensor"], good["left_lower_arm_sensor"], atol=1e-6)
        np.testing.assert_allclose(second["left_upper_arm_sensor"], good["left_upper_arm_sensor"], atol=1e-6)
        np.testing.assert_allclose(second["right_upper_arm_sensor"], later["right_upper_arm_sensor"], atol=1e-6)
        self.assertEqual(reader.bad, 2)
        reader.close()
        server.close()


if __name__ == "__main__":
    unittest.main()

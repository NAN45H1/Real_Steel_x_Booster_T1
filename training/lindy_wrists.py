"""Rokoko suit -> the angles of Lindy's custom wrists (roll and pitch on each arm, mj_env27.WRISTS order).

    python training/lindy_wrists.py record takes/wave.jsonl         # like rokoko_to_t1 record, plus hand rotations
    python training/lindy_wrists.py retarget takes/wave.jsonl       # -> training/motions/wave_wrists.csv (34 columns)

The 34-column CSV is a T1 motion CSV (root xyz, quaternion xyzw, Booster's 23 joints; rokoko_to_t1.py's
retargeting, unchanged) with 4 more columns: left roll, left pitch, right roll, right pitch (rad).
Live, WristRetargeter is called once per suit frame next to live_suit.LiveRetargeter: it takes that frame's
bone positions and hand rotations and the robot's retargeted 23 joints, and gives the 4 wrist targets
(mj_env27.TrackingEnv27.set_wrists in MuJoCo; the Ti5 motors on Lindy).

How: the stream gives each bone's world rotation. Your hand's turn since the calibration frame, applied to
where your fingers and palm pointed then, gives where they point now. Both are taken into your chest's frame
and then into Lindy's trunk frame, so how Lindy's arm is posed (by rokoko_to_t1's arm solver) doesn't matter:
the wrist makes up whatever turn is left between the robot's forearm and your hand. Roll turns about the
forearm, pitch bends toward the palm (lindy_arm_model.py's conventions), each clipped to its range.

GUESSES, to check with the suit (and measure on Lindy, training/WRIST_GANTRY.md):
- at the calibration frame (standing straight, arms hanging), your fingers point along your forearm and your
  palms face your thighs;
- Lindy's wrist zero has the palm facing the side the elbow bends to (lindy_arm_model.py). With palms facing your
  thighs, your neutral is about a quarter turn of roll from there, so ROLL_OFFSET may be needed once measured;
- only the hand bone's rotation is used, not the fingers.
"""
import argparse
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

import rokoko_to_t1 as rt

HANDS = ("leftHand", "rightHand")
POS_BONES = rt.BONES   # every position rokoko_to_t1 uses (hips, arms, spine, feet...)
ROLL_OFFSET = {"left": 0.0, "right": 0.0}   # rad, added to roll once the real wrist zero is measured


def quat_matrix(q):
    """Rotation matrix of a unit quaternion (w, x, y, z)."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def split_body(body):
    """A stream actor's body -> ({bone: (x, y, z)}, {hand bone: (w, x, y, z)})."""
    pos = {b: (body[b]["position"]["x"], body[b]["position"]["y"], body[b]["position"]["z"]) for b in POS_BONES}
    rot = {b: (body[b]["rotation"]["w"], body[b]["rotation"]["x"], body[b]["rotation"]["y"],
               body[b]["rotation"]["z"]) for b in HANDS}
    return pos, rot


def _unit(v):
    return v / np.linalg.norm(v)


def _signed_angle(a, b, axis):
    """Angle turning a onto b about axis (both projected off the axis)."""
    a = _unit(a - np.dot(a, axis) * axis)
    b = _unit(b - np.dot(b, axis) * axis)
    return float(np.arctan2(np.dot(np.cross(a, b), axis), np.dot(a, b)))


class WristRetargeter:
    """Calibration frame -> callable: (bone positions, hand rotations, robot's 23 joints by name) -> 4 wrist angles."""

    def __init__(self, calib_pos, calib_rot):
        import mujoco
        import lindy_arm_model
        p27, _ = lindy_arm_model.write_models()
        self.mujoco = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(p27))
        self.d = mujoco.MjData(self.m)
        self.q_adr = {self.m.joint(j).name: self.m.jnt_qposadr[j] for j in range(1, self.m.njnt)}
        lo, hi = (np.array([self.m.joint(n).range[k] for n in self.wrist_names()]) for k in (0, 1))
        self.lo, self.hi = lo, hi

        p = {b: np.asarray(v, float) for b, v in calib_pos.items()}
        # Rokoko's Y-up world -> z-up as rokoko_to_t1.to_robot_axes: (x, y, z) -> (z, x, y), and mirror y if
        # Rokoko's world turns out left-handed (forward x left must point up).
        self.flip = np.array([1.0, 1.0, 1.0])
        P = self._axes
        left = P(p["leftUpLeg"] - p["rightUpLeg"])
        fwd = P(p["leftToe"] + p["rightToe"] - p["leftFoot"] - p["rightFoot"])
        if np.cross(fwd, left)[2] < 0:
            self.flip = np.array([1.0, -1.0, 1.0])
        self.cal = {}
        for side, other in (("left", "right"), ("right", "left")):
            fingers = _unit(P(p[side + "Hand"] - p[side + "LowerArm"]))       # GUESS: along the forearm
            medial = P(p[other + "UpLeg"] - p[side + "UpLeg"])                 # GUESS: palm toward the thigh
            palm = _unit(medial - np.dot(medial, fingers) * fingers)
            self.cal[side] = (self._rot(calib_rot[side + "Hand"]), fingers, palm)

    @staticmethod
    def wrist_names():
        return ["left_wrist_roll_joint", "left_wrist_pitch_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint"]

    def _axes(self, v):
        """A Rokoko-world vector in z-up axes (rokoko_to_t1's, without the heading turn)."""
        v = np.asarray(v, float)
        return np.array([v[2], v[0], v[1]]) * self.flip

    def _rot(self, q):
        """A Rokoko-world rotation in the same z-up axes."""
        F = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]) * self.flip[:, None]
        return F @ quat_matrix(q) @ F.T

    def human_hand(self, pos, rot, side):
        """Your fingers' and palm's directions now, in your chest frame."""
        r0, fingers0, palm0 = self.cal[side]
        turn = self._rot(rot[side + "Hand"]) @ r0.T
        P = self._axes
        chest = rt._frame(y=P(np.subtract(pos["leftUpperArm"], pos["rightUpperArm"])),
                          z=P(np.subtract(pos["neck"], pos["spine"])))
        return chest.T @ (turn @ fingers0), chest.T @ (turn @ palm0)

    def __call__(self, pos, rot, joints):
        """joints: {joint name: angle} for Booster's 23 (e.g. from rokoko_to_t1's retargeted row)."""
        mj = self.mujoco
        self.d.qpos[:] = 0
        self.d.qpos[3] = 1
        for n, v in joints.items():
            self.d.qpos[self.q_adr[n]] = v
        mj.mj_kinematics(self.m, self.d)
        trunk = self.d.xmat[self.m.body("trunk").id].reshape(3, 3)
        out = []
        for side, s in (("left", 1.0), ("right", -1.0)):
            mount = self.d.xmat[self.m.body(side + "_wrist_mount").id].reshape(3, 3)
            hand0 = self.d.xmat[self.m.body(side + "_inspire_hand").id].reshape(3, 3)   # wrists at 0
            d0 = mount @ [0, 1, 0]                       # roll axis = fingers at zero
            p0 = hand0 @ [1, 0, 0]                       # palm at zero
            a0 = np.cross(d0, p0)                        # pitch axis at zero (lindy_arm_model: d x p)
            fingers, palm = self.human_hand(pos, rot, side)
            d = _unit(trunk @ fingers)
            p = trunk @ palm
            p = _unit(p - np.dot(p, d) * d)
            pitch = float(np.arctan2(-np.dot(p, d0), np.dot(d, d0)))
            roll = _signed_angle(a0, np.cross(d, p), d0) + ROLL_OFFSET[side]
            out += [roll, pitch]
        return np.clip(np.array(out), self.lo, self.hi)


# ----------------------------------------------------------------------------- takes

def record(path, port=rt.PORT, actor=None):
    """rokoko_to_t1.record, plus both hands' rotations on every line."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", port))
    sock.settimeout(0.5)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    print("Recording Rokoko Studio's stream on UDP %d to %s. Ctrl+C to stop." % (port, path))
    n, t0 = 0, None
    with open(path, "w") as f:
        try:
            while True:
                try:
                    packet, _ = sock.recvfrom(1 << 17)
                except (socket.timeout, ConnectionResetError):
                    continue
                now = time.monotonic()
                name, body = rt.find_actor(rt.decode(packet), actor)
                if body is None or not set(HANDS) <= body.keys():
                    raise SystemExit("the stream has no actor with all of: " + ", ".join(POS_BONES + list(HANDS)))
                t0 = now if t0 is None else t0
                f.write(json.dumps({"t": round(now - t0, 4), "actor": name,
                                    "bones": {b: body[b]["position"] for b in POS_BONES},
                                    "hands": {b: body[b]["rotation"] for b in HANDS}}) + "\n")
                n += 1
        except KeyboardInterrupt:
            pass
    sock.close()
    print("Saved %d frames to %s" % (n, path))


def retarget_take(path):
    """A take from `record` -> (N, 34) rows at rokoko_to_t1.FPS: the T1 CSV columns, then the 4 wrists."""
    t, pos, rots = [], {b: [] for b in POS_BONES}, {b: [] for b in HANDS}
    with open(path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                t.append(row["t"])
                for b in POS_BONES:
                    pos[b].append([row["bones"][b][k] for k in "xyz"])
                for b in HANDS:
                    rots[b].append([row["hands"][b][k] for k in "wxyz"])
    t = np.asarray(t, float)
    pos = rt.resample(t, {b: np.asarray(v, float) for b, v in pos.items()})
    ts = np.arange(t[0], t[-1] + 1e-9, 1.0 / rt.FPS)
    nearest = np.clip(np.searchsorted(t, ts), 0, len(t) - 1)
    rots = {b: np.asarray(v, float)[nearest] for b, v in rots.items()}
    rows, _ = rt.retarget({b: v for b, v in pos.items() if b in rt.BONES})
    wr = WristRetargeter({b: v[0] for b, v in pos.items()}, {b: v[0] for b, v in rots.items()})
    wrists = np.array([wr({b: v[i] for b, v in pos.items()}, {b: v[i] for b, v in rots.items()},
                          dict(zip(rt.JOINTS, rows[i, 7:]))) for i in range(len(rows))])
    return np.concatenate([rows, wrists], axis=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="record Rokoko Studio's stream, with hand rotations")
    r.add_argument("take")
    r.add_argument("--actor")
    g = sub.add_parser("retarget", help="take -> training/motions/<take>_wrists.csv (34 columns)")
    g.add_argument("take")
    args = ap.parse_args(argv)
    if args.cmd == "record":
        record(args.take, actor=args.actor)
    else:
        rows = retarget_take(args.take)
        out = rt.MOTIONS / (Path(args.take).stem + "_wrists.csv")
        rt.write_csv(rows, out)
        print("Wrote %s: %d frames; wrist range left roll %.2f..%.2f, pitch %.2f..%.2f rad"
              % (out, len(rows), rows[:, 30].min(), rows[:, 30].max(), rows[:, 31].min(), rows[:, 31].max()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

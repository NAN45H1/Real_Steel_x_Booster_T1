"""Rokoko Smartsuit take -> Booster T1 motion CSV, ready for `lindy_train.py motion`.

    python training/rokoko_to_t1.py record takes/punch.jsonl      # play the take in Rokoko Studio; Ctrl+C to stop
    python training/rokoko_to_t1.py retarget takes/punch.jsonl    # -> training/motions/punch.csv (50 fps)
    python training/rokoko_to_t1.py view training/motions/punch.csv
    python training/lindy_train.py motion training/motions/punch.csv --fps 50

Runs on the laptop in the sim venv (`python training/setup_env.py sim`): it needs only numpy, MuJoCo
and Booster's T1_23dof.xml from external/booster_assets, the same model booster_train trains on.

Recording: Rokoko Studio's Custom stream (JSON, port 14043, the same one t1_arm_follow uses) sends
every bone's world position. Playing a recorded take in Studio streams it the same way as a live
suit. `record` saves one line per frame: receive time and the actor's bones.

The take must START WITH YOU STANDING STILL AND STRAIGHT, feet flat, for about a second. That first
frame is the reference for "upright" (trunk, pelvis) and "flat" (feet).

Retargeting follows GMR's recipe (github.com/YanjieZe/GMR: scale the human, then whole-body IK on
the robot model with position and orientation targets), written here as a small damped
least-squares IK on MuJoCo's Jacobians so it needs no extra packages:
- Human positions are scaled by robot leg length / human leg length (measured from the take).
- Pelvis: position and orientation (from the hips and spine). Trunk: orientation (from the
  shoulders and neck). Waist yaw makes up the twist between them.
- Feet: position and orientation (pitch and yaw from ankle -> toe). Knees: position, lower weight.
- Arms: not IK. Your upper-arm and forearm directions in your trunk frame go through the same
  closed-form solver as t1_arm_follow (inspire_hand_ros2/t1_arms.py), which stays inside the joint
  limits and on the solution nearest the previous frame.
- Every joint's speed is capped (MAX_JOINT_SPEED), so a pose outside the T1's reach makes a joint
  swing over instead of jumping when you come back in range.
- Joint limits from the model. A weak pull toward Booster's standing pose settles the joints the
  targets leave free (the head).
- Finally the whole motion is lifted so the lowest point of either sole touches the floor.

GUESSES, not yet checked against a real suit take (see README "Our own motions"):
- Bone names hip/spine/neck/*UpperArm/*LowerArm/*Hand/*UpLeg/*Leg/*Foot/*Toe are the JSON v3 names
  from Rokoko Studio 2.6.2; only the arm ones have been used before (t1_arm_follow).
- *Toe is assumed to be the ball of the foot, so ankle -> toe gives the foot's pitch and yaw.
- Ankle roll is not measured (the stream's positions can't show it): the sole is kept level sideways.
- The head isn't retargeted; it stays at 0.
- Task weights (WEIGHTS) are a first choice, not tuned on real takes.
"""
import argparse
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "inspire_hand_ros2"))
from inspire_hand_ros2 import t1_arms  # noqa: E402  (pure Python arm solver shared with t1_arm_follow)

MODEL = REPO / "external" / "booster_assets" / "robots" / "T1" / "T1_23dof.xml"
MOTIONS = REPO / "training" / "motions"
PORT = 14043
FPS = 50  # booster_train's own motions and its output rate

# Booster's T1 CSV joint order (booster_train T1_CSV_JOINT_NAMES), which is also T1_23dof.xml's order.
JOINTS = ["aahead_yaw_joint", "aahead_pitch_joint",
          "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_pitch_joint", "left_elbow_yaw_joint",
          "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_pitch_joint",
          "right_elbow_yaw_joint", "waist_yaw_joint"] + [
          "%s_%s_joint" % (side, j) for side in ("left", "right")
          for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")]

BONES = ["spine", "neck"] + ["%s%s" % (side, b) for side in ("left", "right")
                             for b in ("UpperArm", "LowerArm", "Hand", "UpLeg", "Leg", "Foot", "Toe")]

ARMS = {"left": slice(2, 6), "right": slice(6, 10)}  # in JOINTS, t1_arms order: pitch, roll, twist, elbow
# Booster's own standing pose (booster_gym deploy/configs/T1.yaml), arms down as in t1_arm_follow.
STAND = {"left_hip_pitch_joint": -0.2, "left_knee_pitch_joint": 0.4, "left_ankle_pitch_joint": -0.25,
         "right_hip_pitch_joint": -0.2, "right_knee_pitch_joint": 0.4, "right_ankle_pitch_joint": -0.25}
STAND.update(zip(JOINTS[ARMS["left"]], t1_arms.LEFT_REST))
STAND.update(zip(JOINTS[ARMS["right"]], t1_arms.RIGHT_REST))

# GUESS: first choice of task weights (position: per metre, orientation: per radian).
WEIGHTS = {"pelvis_pos": 10.0, "pelvis_rot": 3.0, "trunk_rot": 3.0, "foot_pos": 10.0, "foot_rot": 2.0,
           "knee_pos": 2.0, "posture": 0.05, "damping": 1e-3}

SOLE_BOX = ((0.0101079, 0.0, -0.0214208), (0.112434, 0.05, 0.02183))  # foot collision box in ankle_roll_link
# GUESS: top joint speed in the motion. When your pose is outside the T1's range (an arm behind
# your back, a leg crossed further in than the hip allows), the nearest reachable pose can switch
# suddenly once you come back in range; the joint then moves over at this speed instead of jumping.
# The motors' own limits are 12.6-17.6 rad/s (T1_23dof.urdf); Booster's dance peaks near 13.
MAX_JOINT_SPEED = 10.0  # rad/s
MAX_GAP = 0.25          # s without stream frames before a take counts as broken


# ---------------------------------------------------------------------------------------- record

def decode(packet):
    try:
        return json.loads(packet)
    except (UnicodeDecodeError, ValueError):
        import lz4.frame  # Studio's LZ4 option; pip install lz4
        return json.loads(lz4.frame.decompress(packet))


def find_actor(frame, actor=None):
    """(name, body) of the first actor that has every bone the retargeter uses, else (None, None)."""
    for a in (frame.get("scene", frame).get("actors") or []):
        if actor and a.get("name") != actor:
            continue
        body = a.get("body") or {}
        if set(BONES) <= body.keys():
            return a.get("name"), body
    return None, None


def record(path, port=PORT, actor=None):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", port))
    sock.settimeout(0.5)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    print("Recording Rokoko Studio's stream on UDP %d to %s. Ctrl+C to stop." % (port, path))
    n, t0, last_print = 0, None, 0.0
    with open(path, "w") as f:
        try:
            while True:
                try:
                    packet, _ = sock.recvfrom(1 << 17)
                except socket.timeout:
                    print("  waiting for Rokoko Studio...", flush=True)
                    continue
                except ConnectionResetError:  # Windows reports stray ICMP errors on UDP sockets
                    continue
                now = time.monotonic()
                name, body = find_actor(decode(packet), actor)
                if body is None:
                    raise SystemExit("the stream has no actor with all of: " + ", ".join(BONES))
                t0 = now if t0 is None else t0
                f.write(json.dumps({"t": round(now - t0, 4), "actor": name,
                                    "bones": {b: body[b]["position"] for b in BONES}}) + "\n")
                n += 1
                if now - last_print > 1.0:
                    print("  %s: %d frames, %.1f s" % (name, n, now - t0), flush=True)
                    last_print = now
        except KeyboardInterrupt:
            pass
    sock.close()
    print("Saved %d frames to %s" % (n, path))


# ----------------------------------------------------------------------------- human side

def load_take(path):
    """Receive times (N,) and bone positions {bone: (N, 3)} in Rokoko's world axes."""
    t, pos = [], {b: [] for b in BONES}
    with open(path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                t.append(row["t"])
                for b in BONES:
                    p = row["bones"][b]
                    pos[b].append((p["x"], p["y"], p["z"]))
    if len(t) < 2:
        raise SystemExit("%s has fewer than 2 frames" % path)
    t = np.asarray(t, float)
    gap = np.diff(t).max()
    if gap > MAX_GAP:
        raise SystemExit("%s has a %.2f s gap in the stream; record it again" % (path, gap))
    return t, {b: np.asarray(v, float) for b, v in pos.items()}


def resample(t, pos, fps=FPS):
    """Bone positions at a steady `fps`, by linear interpolation over the receive times."""
    ts = np.arange(t[0], t[-1] + 1e-9, 1.0 / fps)
    return {b: np.stack([np.interp(ts, t, p[:, k]) for k in range(3)], axis=1) for b, p in pos.items()}


def to_robot_axes(pos, ref=0):
    """Rokoko's Y-up world (handedness unknown) -> right-handed z-up, facing +x at frame `ref`
    (the first frame of a take), pelvis above the origin at frame `ref`."""
    p = {b: np.stack([v[:, 2], v[:, 0], v[:, 1]], axis=1) for b, v in pos.items()}  # right-handed if Rokoko is
    left = p["leftUpLeg"][ref] - p["rightUpLeg"][ref]
    fwd = (p["leftToe"][ref] + p["rightToe"][ref] - p["leftFoot"][ref] - p["rightFoot"][ref])
    if np.cross(fwd, left)[2] < 0:  # forward x left must point up; if not, Rokoko's world was left-handed
        p = {b: v * (1, -1, 1) for b, v in p.items()}
        fwd = fwd * (1, -1, 1)
    yaw = np.arctan2(fwd[1], fwd[0])
    c, s = np.cos(-yaw), np.sin(-yaw)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    pelvis0 = (p["leftUpLeg"][ref] + p["rightUpLeg"][ref]) / 2
    origin = np.array([pelvis0[0], pelvis0[1], 0.0])
    return {b: (v - origin) @ rz.T for b, v in p.items()}


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _frame(y, z):
    """Rotation matrices (N, 3, 3) with y exactly along `y` and z as close to `z` as possible."""
    y = _unit(y)
    z = _unit(z - (z * y).sum(-1, keepdims=True) * y)
    return np.stack([np.cross(y, z), y, z], axis=-1)


def _foot_frame(knee, ankle, toe):
    """Foot rotation: x along ankle -> toe, y level sideways (GUESS: the sole doesn't roll).
    Sideways comes from the plane of the shin and the foot, so it stays defined with the toes
    pointing straight down."""
    side = np.cross(knee - ankle, toe - ankle)
    side[..., 2] = 0.0
    y = _unit(side)
    x = toe - ankle
    x = _unit(x - (x * y).sum(-1, keepdims=True) * y)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def _upright(r0):
    """Heading of r0 with no tilt: rotation about z."""
    yaw = np.arctan2(r0[1, 0], r0[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def human_targets(pos, scale, ref=0):
    """Per-frame targets for the robot, in robot axes. Frame `ref` (the first of a take) = standing straight,
    feet flat."""
    pelvis = (pos["leftUpLeg"] + pos["rightUpLeg"]) / 2
    rots = {
        "pelvis": _frame(y=pos["leftUpLeg"] - pos["rightUpLeg"], z=pos["spine"] - pelvis),
        "trunk": _frame(y=pos["leftUpperArm"] - pos["rightUpperArm"], z=pos["neck"] - pos["spine"]),
        "left_foot": _foot_frame(pos["leftLeg"], pos["leftFoot"], pos["leftToe"]),
        "right_foot": _foot_frame(pos["rightLeg"], pos["rightFoot"], pos["rightToe"]),
    }
    # Take frame `ref` as upright / flat: whatever tilt each human frame has there is removed.
    rots = {k: r @ (r[ref].T @ _upright(r[ref])) for k, r in rots.items()}
    out = {"pelvis_pos": pelvis * scale, "knee_pos": {}, "foot_pos": {}, "upper": {}, "fore": {}}
    out.update({k + "_rot": r for k, r in rots.items()})
    for side in ("left", "right"):
        out["knee_pos"][side] = pos[side + "Leg"] * scale
        out["foot_pos"][side] = pos[side + "Foot"] * scale
        out["upper"][side] = _unit(pos[side + "LowerArm"] - pos[side + "UpperArm"])
        out["fore"][side] = _unit(pos[side + "Hand"] - pos[side + "LowerArm"])
    return out


def human_leg_length(pos):
    legs = [np.linalg.norm(pos[s + "Leg"] - pos[s + "UpLeg"], axis=1)
            + np.linalg.norm(pos[s + "Foot"] - pos[s + "Leg"], axis=1) for s in ("left", "right")]
    return float(np.median(np.concatenate(legs)))


# ----------------------------------------------------------------------------- robot side

class T1:
    """Booster's T1_23dof.xml with a whole-body damped least-squares IK."""

    def __init__(self, xml=MODEL):
        import mujoco
        if not Path(xml).is_file():
            raise SystemExit("no T1 model at %s; run  python training/setup_env.py sim" % xml)
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        names = [self.m.joint(j).name for j in range(1, self.m.njnt)]
        if names != JOINTS:
            raise SystemExit("T1_23dof.xml joint order differs from Booster's CSV order: %s" % names)
        self.body = {self.m.body(b).name: b for b in range(self.m.nbody)}
        self.lo, self.hi = self.m.jnt_range[1:, 0], self.m.jnt_range[1:, 1]
        self.stand = np.array([STAND.get(j, 0.0) for j in JOINTS])
        arm_dofs = {6 + j for sl in ARMS.values() for j in range(sl.start, sl.stop)}
        self.ik_dofs = [k for k in range(self.m.nv) if k not in arm_dofs]
        self.reset()
        x = lambda n: self.d.xpos[self.body[n]].copy()
        self.leg_length = float(np.linalg.norm(x("left_knee_pitch_link") - x("left_hip_pitch_link"))
                                + np.linalg.norm(x("left_ankle_roll_link") - x("left_knee_pitch_link")))

    def reset(self):
        """Standing pose: the IK and the arm solver start every new motion from here."""
        self.d.qpos[:] = 0
        self.d.qpos[3] = 1
        self.d.qpos[7:] = self.stand
        self.d.qpos[2] = 0.68
        self._fk()

    def _fk(self):
        self.mj.mj_kinematics(self.m, self.d)
        self.mj.mj_comPos(self.m, self.d)

    def point(self, body, local=(0.0, 0.0, 0.0)):
        b = self.body[body]
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ np.asarray(local)

    def _rows(self, body, local, target_pos, target_rot, w_pos, w_rot):
        """Weighted Jacobian rows and errors for one body."""
        b = self.body[body]
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        p = self.point(body, local)
        self.mj.mj_jac(self.m, self.d, jp, jr, p, b)
        rows, errs = [], []
        if target_pos is not None:
            rows.append(w_pos * jp)
            errs.append(w_pos * (target_pos - p))
        if target_rot is not None:
            r_err = target_rot @ self.d.xmat[b].reshape(3, 3).T
            q = np.zeros(4)
            self.mj.mju_mat2Quat(q, r_err.flatten())
            v = np.zeros(3)
            self.mj.mju_quat2Vel(v, q, 1.0)
            rows.append(w_rot * jr)
            errs.append(w_rot * v)
        return rows, errs

    def solve(self, tg, i, iterations=30, tol=1e-5):
        """Frame i of the targets, starting from the current pose. Returns qpos (30,)."""
        prev = self.d.qpos[7:].copy()
        q = self._solve_body(tg, i, iterations, tol)
        r = tg["trunk_rot"][i]
        for side, sl in ARMS.items():
            u, f = r.T @ tg["upper"][side][i], r.T @ tg["fore"][side][i]  # in your trunk frame
            q[7:][sl] = t1_arms.solve_arm(side, tuple(u), tuple(f), tuple(prev[sl]))
        if i > 0:
            step = MAX_JOINT_SPEED / FPS
            q[7:] = prev + np.clip(q[7:] - prev, -step, step)
        self.d.qpos[:] = q
        return q

    def _solve_body(self, tg, i, iterations, tol):
        """Whole-body IK for everything but the arms."""
        w = WEIGHTS
        for _ in range(iterations):
            self._fk()
            rows, errs = [], []
            tasks = [("waist_yaw_link", (0, 0, 0), tg["pelvis_pos"][i], tg["pelvis_rot"][i], w["pelvis_pos"],
                      w["pelvis_rot"]),
                     ("trunk", (0, 0, 0), None, tg["trunk_rot"][i], 0, w["trunk_rot"])]
            for side in ("left", "right"):
                tasks += [(side + "_ankle_roll_link", (0, 0, 0), tg["foot_pos"][side][i], tg[side + "_foot_rot"][i],
                           w["foot_pos"], w["foot_rot"]),
                          (side + "_knee_pitch_link", (0, 0, 0), tg["knee_pos"][side][i], None, w["knee_pos"], 0)]
            for t in tasks:
                r, e = self._rows(*t)
                rows += r
                errs += e
            J, e = np.vstack(rows), np.concatenate(errs)
            reg = np.full(self.m.nv, w["damping"])
            reg[6:] += w["posture"] ** 2
            pull = np.zeros(self.m.nv)
            pull[6:] = w["posture"] ** 2 * (self.stand - self.d.qpos[7:])
            dq = np.zeros(self.m.nv)  # arm joints stay put: solve() sets them in closed form
            k = self.ik_dofs
            dq[k] = np.linalg.solve((J.T @ J + np.diag(reg))[np.ix_(k, k)], (J.T @ e + pull)[k])
            self.mj.mj_integratePos(self.m, self.d.qpos, dq, 1.0)
            self.d.qpos[7:] = np.clip(self.d.qpos[7:], self.lo, self.hi)
            if np.abs(dq).max() < tol:
                break
        return self.d.qpos.copy()

    def lowest_sole(self, qpos):
        """Lowest z of either foot's collision box at this pose."""
        self.d.qpos[:] = qpos
        self._fk()
        (cx, cy, cz), (hx, hy, hz) = SOLE_BOX
        corners = [(cx + sx * hx, cy + sy * hy, cz - hz) for sx in (-1, 1) for sy in (-1, 1)]
        return min(self.point(f, c)[2] for f in ("left_ankle_roll_link", "right_ankle_roll_link") for c in corners)


def retarget(pos, robot=None, ref=0):
    """Bone positions at FPS, in Rokoko axes -> (N, 30) T1 CSV rows. Frame `ref` is the human standing
    straight with feet flat (a suit take starts that way; bvh_to_t1.py picks one in a mocap clip)."""
    robot = robot or T1()
    robot.reset()   # a robot reused for many clips must not carry the last clip's pose (and arm branch) over
    pos = to_robot_axes(pos, ref)
    scale = robot.leg_length / human_leg_length(pos)
    tg = human_targets(pos, scale, ref)
    n = len(tg["pelvis_pos"])
    q = np.empty((n, robot.m.nq))
    for i in range(n):
        q[i] = robot.solve(tg, i, iterations=200 if i == 0 else 30)
    floor = min(robot.lowest_sole(qi) for qi in q)
    q[:, 2] -= floor
    rows = np.concatenate([q[:, 0:3], q[:, [4, 5, 6, 3]], q[:, 7:]], axis=1)  # quaternion wxyz -> xyzw
    return rows, scale


def write_csv(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, rows, delimiter=",", fmt="%.6f")


def view(csv, fps=FPS):
    """Play a T1 CSV on the model in a MuJoCo window (kinematic: no physics, nothing falls)."""
    import mujoco.viewer
    robot = T1()
    rows = np.loadtxt(csv, delimiter=",", ndmin=2)
    with mujoco.viewer.launch_passive(robot.m, robot.d) as v:
        while v.is_running():
            for r in rows:
                if not v.is_running():
                    break
                robot.d.qpos[:] = np.concatenate([r[0:3], r[[6, 3, 4, 5]], r[7:]])
                mujoco.mj_forward(robot.m, robot.d)
                v.sync()
                time.sleep(1.0 / fps)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="save Rokoko Studio's stream (live suit or a playing take)")
    r.add_argument("take", help="output .jsonl")
    r.add_argument("--port", type=int, default=PORT)
    r.add_argument("--actor", help="actor name in Studio (default: the first one with a full suit)")
    t = sub.add_parser("retarget", help="recorded take -> T1 motion CSV at %d fps" % FPS)
    t.add_argument("take")
    t.add_argument("--out", help="default: training/motions/<take name>.csv")
    v = sub.add_parser("view", help="play a T1 motion CSV in MuJoCo")
    v.add_argument("csv")
    v.add_argument("--fps", type=int, default=FPS)
    args = ap.parse_args(argv)

    if args.cmd == "record":
        record(args.take, args.port, args.actor)
    elif args.cmd == "retarget":
        out = Path(args.out) if args.out else MOTIONS / (Path(args.take).stem + ".csv")
        t, pos = load_take(args.take)
        rows, scale = retarget(resample(t, pos))
        write_csv(rows, out)
        print("%d frames (%.1f s at %d fps), human scaled by %.2f -> %s" % (len(rows), len(rows) / FPS, FPS, scale, out))
        print("Check it:  python training/rokoko_to_t1.py view %s" % out)
        print("Then:      python training/lindy_train.py motion %s --fps %d" % (out, FPS))
    else:
        view(args.csv, args.fps)
    return 0


if __name__ == "__main__":
    sys.exit(main())

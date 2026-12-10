"""Smartsuit Pro II -> our live pipeline, through Rokoko's Device SDK instead of Rokoko Studio.

    rokoko-sdk                                              # Rokoko's own driver, from the Device SDK
    python training/rokoko_sdk_stream.py --height 1.80      # this file: stand still, then raise both arms forward
    python training/lindy_live.py ... / rokoko_to_t1.py record ...   # unchanged, they get the same stream as from Studio

Why: Studio's livestream needs a paid seat. The Device SDK is Rokoko's documented interface for reading
their devices from your own program (sdk.rokoko.com; it needs Rokoko's SDK licence, which is how it got on
the laptop). Its driver serves each device's sensors over RGMP (TCP, default 127.0.0.1:12276, spec:
sdk.rokoko.com/reference/rgmp). This file only reads that stream, as documented.

The SDK has no skeleton ("has no notion of a skeleton", sdk.rokoko.com/guides/calibration): it gives each
of the suit's 19 sensors' ORIENTATION (quaternion x y z w, relative to LTP_NED). So this file has its own
small body solver, then sends the bone positions on as Studio's Custom JSON stream (UDP, default
127.0.0.1:14043), the format live_suit.py and rokoko_to_t1.py already read. Nothing else changes.

Solver:
- Calibration, two poses, a few seconds each. 1) Stand still and straight, arms down by your sides, feet
  forward: every body part's orientation then = "straight". 2) Raise both arms straight forward to shoulder
  height: the axis the upper arms turned about is your left-right axis, which gives your heading without
  knowing how the sensors are mounted.
- Each frame: each body part's rotation since pose 1, in your body axes, turns a fixed skeleton (bone
  lengths from your height, Winter's anthropometric ratios) at the joints, from the pelvis out.
- Position on the floor: the lower foot is the stance foot and stays put; the pelvis hangs off it. So you can
  walk and crouch; jumps and stairs are not tracked.

GUESSES, not yet checked against the real suit:
- Which sensors drive which part: pelvis = both hip sensors, lower spine = both lower_back sensors, upper
  chest = both shoulder sensors (all from sdk.rokoko.com/reference/products/smartsuit-pro-ii names).
- Segment lengths are average-body ratios, scaled by --height. The retargeter rescales by leg length anyway.
- The Smartsuit Pro DS8C is the Smartsuit Pro II (the SDK supports only the II).
"""
import argparse
import json
import socket
import struct
import time

import numpy as np

DRIVER_HOST, DRIVER_PORT = "127.0.0.1", 12276   # rgmp_stream.py's defaults
OUT_HOST, OUT_PORT = "127.0.0.1", 14043         # live_suit.py / rokoko_to_t1.py PORT
ACTOR = "sdk"

STREAM_DEFINITION, DATA_FRAME, DEVICE_DISCONNECT = 1, 2, 3
SCALARS = {"INT32": "i", "UINT32": "I", "INT64": "q", "UINT64": "Q", "FLOAT": "f", "DOUBLE": "d"}

# body part -> its sensors (rotations averaged). Hands are left out: a glove-ready suit has none, and the
# retargeter only needs the wrist position, which the forearm gives.
SEGMENTS = {"pelvis": ("left_hip_sensor", "right_hip_sensor"),
            "lower_spine": ("left_lower_back_sensor", "right_lower_back_sensor"),
            "chest": ("left_shoulder_sensor", "right_shoulder_sensor")}
for _side in ("left", "right"):
    for _part in ("upper_arm", "lower_arm", "upper_leg", "lower_leg", "foot"):
        SEGMENTS["%s_%s" % (_side, _part)] = ("%s_%s_sensor" % (_side, _part),)
SENSORS = sorted({s for group in SEGMENTS.values() for s in group})

# Fractions of body height (Winter, Biomechanics and Motor Control of Human Movement, segment lengths).
RATIO = {"hip_height": 0.530, "hip_half_width": 0.055, "pelvis_to_spine": 0.05, "lower_spine": 0.12,
         "chest": 0.11, "shoulder_drop": 0.03, "shoulder_half_width": 0.129, "upper_arm": 0.186,
         "forearm": 0.146, "thigh": 0.245, "shank": 0.246, "ankle_height": 0.039, "ankle_to_ball": 0.075}
STANCE_SWITCH = 0.01    # m the other foot must be lower before it becomes the stance foot
MIN_ARM_RAISE = np.radians(45)


# ----------------------------------------------------------------------------------- RGMP reader

def _recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("the Rokoko SDK driver closed the connection")
        buf += chunk
    return buf


def read_frame(sock):
    """(frame type, payload) of the next RGMP frame: uint32 type, uint32 length, payload (little-endian)."""
    kind, length = struct.unpack("<II", _recv_exact(sock, 8))
    return kind, _recv_exact(sock, length)


def value_count(data_type):
    """Number of scalars in one RGMP value: FLOAT -> 1, FLOAT[4] -> 4, DOUBLE[3,3] -> 9."""
    _, _, dims = data_type.partition("[")
    return int(np.prod([int(d) for d in dims.rstrip("]").split(",")])) if dims else 1


def value_format(data_type):
    """struct format of one RGMP value: FLOAT[4] -> '4f'."""
    return "%d%s" % (value_count(data_type), SCALARS[data_type.partition("[")[0]])


class Device:
    """One device's stream definition: decodes its data frames into {target_frame: quaternion x y z w}."""

    def __init__(self, definition):
        self.device_type = definition["device_type"]
        self.groups = []
        for group in definition["groups"]:
            fmt = "<" + "".join(value_format(s["data_type"]) for s in group["streams"])
            self.groups.append((struct.Struct(fmt), group["streams"]))

    def orientations(self, payload):
        group_id = struct.unpack_from("<I", payload, 4)[0]
        layout, streams = self.groups[group_id]
        flat = layout.unpack_from(payload, 16)
        out, i = {}, 0
        for s in streams:
            n = value_count(s["data_type"])
            if s["measure_type"] == "ORIENTATION" and s.get("reference_frame") == "LTP_NED":
                out[s["target_frame"]] = np.array(flat[i:i + n], float)
            i += n
        return out


class SuitReader:
    """Newest orientation of every suit sensor, from the SDK driver's RGMP server."""

    def __init__(self, host=DRIVER_HOST, port=DRIVER_PORT):
        self.sock = socket.create_connection((host, port), timeout=5.0)
        self.devices = {}
        self.good = {}      # last usable quaternion of each sensor
        self.bad = 0        # sensor readings replaced by the last usable one

    def _usable(self, quats):
        """A reading that isn't a rotation (not finite, or far from unit length) is replaced by that sensor's
        last usable one: one bad sample from one sensor must not stop the stream (it made the solver's SVD
        fail, 2026-12-10). With no usable reading yet, the frame is skipped."""
        out = {}
        for s, q in quats.items():
            n = np.linalg.norm(q) if np.all(np.isfinite(q)) else 0.0
            if 0.5 < n < 1.5:
                self.good[s] = out[s] = q
            elif s in self.good:
                self.bad += 1
                out[s] = self.good[s]
            else:
                return None
        return out

    def next(self):
        """Blocks until the suit's next data frame; returns {sensor: quaternion x y z w (in LTP_NED)}."""
        while True:
            kind, payload = read_frame(self.sock)
            if kind == STREAM_DEFINITION:
                definition = json.loads(payload.decode("utf-8"))
                self.devices[definition["device_id"]] = Device(definition)
                print("# SDK device %s: %s" % (definition["device_id"], definition["device_type"]), flush=True)
            elif kind == DATA_FRAME:
                device = self.devices[struct.unpack_from("<I", payload, 0)[0]]
                if "Smartsuit" in device.device_type:
                    quats = self._usable(device.orientations(payload))
                    if quats is not None:
                        return quats
            elif kind == DEVICE_DISCONNECT:
                device = self.devices.pop(struct.unpack("<I", payload)[0], None)
                if device is not None and "Smartsuit" in device.device_type:
                    raise ConnectionError("the suit disconnected from the Rokoko SDK driver")

    def close(self):
        self.sock.close()


# -------------------------------------------------------------------------------------- solver

def quat_to_matrix(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mean_rotation(mats):
    """Nearest rotation to the average of rotation matrices."""
    u, _, vt = np.linalg.svd(np.mean(mats, axis=0))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def rotation_axis_angle(r):
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return axis / max(np.linalg.norm(axis), 1e-12), angle


def sensor_rotations(frames):
    """{sensor: mean rotation matrix} over a list of SuitReader frames."""
    return {s: mean_rotation([quat_to_matrix(f[s]) for f in frames]) for s in SENSORS}


def body_axes(stand, arms_forward):
    """Rows: your forward, left and up, in LTP_NED, from the two calibration poses (sensor rotation dicts).
    Raising an arm forward from hanging down turns it about your right (-left) axis."""
    lefts = []
    for side in ("left", "right"):
        s = side + "_upper_arm_sensor"
        axis, angle = rotation_axis_angle(arms_forward[s] @ stand[s].T)
        if angle < MIN_ARM_RAISE:
            raise RuntimeError("the %s arm turned only %.0f deg: raise both arms straight forward"
                               % (side, np.degrees(angle)))
        lefts.append(-axis)
    up = np.array([0.0, 0.0, -1.0])  # NED: z points down
    left = np.mean(lefts, axis=0)
    left -= left.dot(up) * up
    left /= np.linalg.norm(left)
    return np.stack([np.cross(left, up), left, up])


class BodySolver:
    """Sensor orientations -> bone positions (metres; x forward, y left, z up, as at calibration)."""

    def __init__(self, stand, arms_forward, height):
        self.axes = body_axes(stand, arms_forward)
        self.stand = stand
        self.len = {k: v * height for k, v in RATIO.items()}
        self.pelvis = None   # world position of the point between the hip joints
        self.anchor = None   # world position of the stance ankle
        self.stance = None

    def segment_rotations(self, frame):
        """Each body part's rotation since the standing pose, in body axes."""
        out = {}
        for segment, sensors in SEGMENTS.items():
            deltas = [quat_to_matrix(frame[s]) @ self.stand[s].T for s in sensors]
            out[segment] = self.axes @ mean_rotation(deltas) @ self.axes.T
        return out

    def skeleton(self, rot):
        """Bone positions with the pelvis (between the hip joints) at the origin."""
        L = self.len
        z = np.array([0.0, 0.0, 1.0])
        p = {"spine": rot["pelvis"] @ (L["pelvis_to_spine"] * z)}
        chest_base = p["spine"] + rot["lower_spine"] @ (L["lower_spine"] * z)
        p["neck"] = chest_base + rot["chest"] @ (L["chest"] * z)
        for side, sign in (("left", 1.0), ("right", -1.0)):
            shoulder = p["neck"] + rot["chest"] @ np.array([0.0, sign * L["shoulder_half_width"],
                                                            -L["shoulder_drop"]])
            elbow = shoulder + rot[side + "_upper_arm"] @ (-L["upper_arm"] * z)
            hip = rot["pelvis"] @ np.array([0.0, sign * L["hip_half_width"], 0.0])
            knee = hip + rot[side + "_upper_leg"] @ (-L["thigh"] * z)
            ankle = knee + rot[side + "_lower_leg"] @ (-L["shank"] * z)
            p[side + "UpperArm"] = shoulder
            p[side + "LowerArm"] = elbow
            p[side + "Hand"] = elbow + rot[side + "_lower_arm"] @ (-L["forearm"] * z)
            p[side + "UpLeg"] = hip
            p[side + "Leg"] = knee
            p[side + "Foot"] = ankle
            p[side + "Toe"] = ankle + rot[side + "_foot"] @ np.array([L["ankle_to_ball"], 0.0,
                                                                     -L["ankle_height"]])
        return p

    def __call__(self, frame):
        rel = self.skeleton(self.segment_rotations(frame))
        lower = min(("left", "right"), key=lambda s: rel[s + "Foot"][2])
        if self.pelvis is None:
            self.pelvis = np.array([0.0, 0.0, self.len["ankle_height"] - rel[lower + "Foot"][2]])
            self.stance = lower
        elif lower != self.stance and rel[lower + "Foot"][2] < rel[self.stance + "Foot"][2] - STANCE_SWITCH:
            self.stance = lower   # the new stance foot stays where it is under last frame's pelvis
        else:
            self.pelvis = self.anchor - rel[self.stance + "Foot"]
        self.anchor = self.pelvis + rel[self.stance + "Foot"]
        return {b: v + self.pelvis for b, v in rel.items()}


# -------------------------------------------------------------------------------------- output

def studio_packet(bones, actor=ACTOR):
    """Studio's Custom JSON stream shape (scene/actors/body/bone/position), in Studio's Y-up axes:
    Studio x, y, z = our y (left), z (up), x (forward), the inverse of rokoko_to_t1.to_robot_axes."""
    body = {b: {"position": {"x": float(p[1]), "y": float(p[2]), "z": float(p[0])}} for b, p in bones.items()}
    return json.dumps({"version": 3, "scene": {"timestamp": time.time(),
                                               "actors": [{"name": actor, "body": body}]}}).encode()


# ---------------------------------------------------------------------------------------- main

def capture(reader, prompt, seconds):
    print(prompt, flush=True)
    for n in (3, 2, 1):
        print("  %d..." % n, flush=True)
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            reader.next()
    frames, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        frames.append(reader.next())
    missing = [s for s in SENSORS if s not in frames[-1]]
    if missing:
        raise RuntimeError("the suit stream has no orientation for: " + ", ".join(missing))
    return sensor_rotations(frames)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height", type=float, required=True, help="your height in metres")
    ap.add_argument("--driver", default="%s:%d" % (DRIVER_HOST, DRIVER_PORT), help="SDK driver RGMP host:port")
    ap.add_argument("--to", default="%s:%d" % (OUT_HOST, OUT_PORT),
                    help="where to send the Studio-format stream (host:port; Lindy's IP for live runs)")
    ap.add_argument("--actor", default=ACTOR, help="actor name in the stream")
    args = ap.parse_args(argv)
    host, port = args.driver.rsplit(":", 1)
    out_host, out_port = args.to.rsplit(":", 1)

    reader = SuitReader(host, int(port))
    stand = capture(reader, "Stand still and straight, arms down by your sides, feet forward.", 2.0)
    arms = capture(reader, "Raise both arms straight forward to shoulder height and hold.", 1.0)
    solver = BodySolver(stand, arms, args.height)
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print("Streaming to %s:%s. Ctrl+C to stop." % (out_host, out_port), flush=True)
    n, last = 0, time.monotonic()
    try:
        while True:
            out.sendto(studio_packet(solver(reader.next()), args.actor), (out_host, int(out_port)))
            n += 1
            if time.monotonic() - last > 5.0:
                print("  %.0f frames/s%s" % (n / (time.monotonic() - last), ", %d bad sensor readings replaced by "
                      "the last good one so far" % reader.bad if reader.bad else ""), flush=True)
                n, last = 0, time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()
        out.close()


if __name__ == "__main__":
    main()

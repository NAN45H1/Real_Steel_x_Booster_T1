"""Both Rokoko Smartgloves -> both of Lindy's Inspire hands, with a MuJoCo preview.

    pip install mujoco numpy
    python training/lindy_hands.py                          # live gloves (Rokoko Studio Custom JSON stream, UDP 14043)
    python training/lindy_hands.py --demo                   # no gloves: built-in finger moves
    python training/lindy_hands.py --demo --video hands.mp4 --seconds 8   # headless: save a clip (needs imageio)
    python training/lindy_hands.py --demo --snapshot hands.png

Live keys (in the terminal): o + Enter = calibrate OPEN (hand flat, fingers straight),
c + Enter = calibrate CLOSED (fist, thumb folded across the fingers), q + Enter = quit.
Calibration is per glove and saved to ~/.lindy_hands_calibration.json.

The per-glove mapping is inspire_hand_ros2/rokoko.py's GloveMapper (already used by the single-hand
teleop): finger curl is measured from each joint relative to its parent bone, so moving or turning the
whole arm doesn't move the robot's fingers. This file runs one mapper per side on the same stream.

Both hands take six targets 0..1000 (1000 = open, 0 = closed) in the order
little, ring, middle, index, thumb bend, thumb rotate.
Left = Inspire RH56DFX, right = Inspire RH56DTP-2R (Mike's build, 2026-12-05).
Same order and range on both. The left hand talks serial (rh56.py); the RH56DTP-2R talks Modbus TCP
(192.168.11.210:6000 per github.com/rehawild/Inspire-RH56DTP-2R), so it needs its own small driver.

The preview hand is a simple stand-in (palm box, two links per finger, thumb with rotate + bend), not
Inspire's CAD. Its joint ranges are illustrative, so it shows what each target means, not exact geometry.
It's not wired to lindy_live.py or the real hands yet.
"""
import argparse
import json
import math
import os
import select
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "inspire_hand_ros2"))
from inspire_hand_ros2 import rokoko  # noqa: E402  (pure Python glove mapper, no ROS)

SIDES = ("left", "right")
HAND_MODEL = {"left": "RH56DFX", "right": "RH56DTP-2R"}
DOF_NAMES = ("little", "ring", "middle", "index", "thumb_bend", "thumb_rotate")
DEFAULT_CALIBRATION = "~/.lindy_hands_calibration.json"
OPEN = [1000] * 6


class BothHands:
    """One GloveMapper per side, fed from the same Rokoko frame. update(frame) -> {side: six targets or None}."""

    def __init__(self, calibration_file=DEFAULT_CALIBRATION, smoothing=0.5, actor=None):
        self.mappers = {s: rokoko.GloveMapper(s) for s in SIDES}
        self.calibration_file = os.path.expanduser(calibration_file) if calibration_file else None
        self.smoothing, self.actor = smoothing, actor
        self.filtered = {s: None for s in SIDES}
        self.bodies = {s: None for s in SIDES}
        if self.calibration_file and os.path.exists(self.calibration_file):
            with open(self.calibration_file) as f:
                saved = json.load(f)
            for s in SIDES:
                if s in saved:
                    self.mappers[s].load_json(saved[s])

    def update(self, frame):
        out = {}
        for s in SIDES:
            _, body = rokoko.find_glove(frame, s, self.actor)
            self.bodies[s] = body
            if body is None:
                self.filtered[s] = None
                out[s] = None
                continue
            target = self.mappers[s].targets(body)
            f = self.filtered[s]
            f = [float(t) for t in target] if f is None else [a + (1 - self.smoothing) * (t - a) for a, t in zip(f, target)]
            self.filtered[s] = f
            out[s] = [int(round(v)) for v in f]
        return out

    def calibrate(self, pose):
        """Calibrate every glove seen in the last frame. Returns the sides calibrated."""
        done = [s for s in SIDES if self.bodies[s] is not None]
        if not done:
            raise RuntimeError("no glove in the last frame to calibrate from")
        for s in done:
            self.mappers[s].calibrate(pose, self.bodies[s])
        if self.calibration_file:
            with open(self.calibration_file, "w") as f:
                json.dump({s: self.mappers[s].to_json() for s in SIDES}, f, indent=1)
        return done


# ---------------------------------------------------------------------------------------- demo input

def _aa(axis, deg):
    s = math.sin(math.radians(deg) / 2)
    return (math.cos(math.radians(deg) / 2), axis[0] * s, axis[1] * s, axis[2] * s)


def glove_frame(curls, actor="Demo"):
    """Rokoko-style frame of both gloves. curls: {side: [little, ring, middle, index, thumb bend, thumb rotate]}
    each 0 (open) .. 1 (closed). Builds the T-pose and bends each joint about one bone-local axis."""
    qmul, qconj, T = rokoko.qmul, rokoko.qconj, rokoko.TPOSE
    flex, twist = (0, 0, 1), (1, 0, 0)
    body = {}
    for side, c in curls.items():
        hand = T[side + "Hand"]
        bones = {side + "Hand": hand}
        for name, k in zip(rokoko.FINGERS, c[:4]):
            q = qmul(hand, _aa(flex, 80 * k))
            bones[side + name + "Proximal"] = q
            q = qmul(q, _aa(flex, 90 * k))
            bones[side + name + "Medial"] = q
            bones[side + name + "Distal"] = qmul(q, _aa(flex, 50 * k))
        tp = qmul(T[side + "ThumbProximal"], _aa(twist, 45 * c[5]))
        tm = qmul(qmul(tp, qmul(qconj(T[side + "ThumbProximal"]), T[side + "ThumbMedial"])), _aa(flex, 50 * c[4]))
        bones.update({side + "ThumbProximal": tp, side + "ThumbMedial": tm,
                      side + "ThumbDistal": qmul(tm, _aa(flex, 50 * c[4]))})
        body.update({b: {"position": {"x": 0, "y": 0, "z": 0},
                         "rotation": {"w": q[0], "x": q[1], "y": q[2], "z": q[3]}} for b, q in bones.items()})
    return {"version": 3, "scene": {"actors": [{"name": actor, "meta": {"hasGloves": True}, "body": body}]}}


def demo_curls(t):
    """Left hand: a finger wave then a fist. Right hand: count 1..4, then thumb rotate and pinch."""
    w = lambda phase: 0.5 - 0.5 * math.cos(2 * math.pi * (t * 0.5 - phase))
    left = [w(i * 0.15) for i in range(4)] + [w(0.6), w(0.7)]
    step = int(t) % 6
    right = [1.0] * 4 + [1.0, 0.0]
    for i in range(min(step, 4)):
        right[3 - i] = 0.0  # index first
    if step >= 4:
        right = [0.0, 0.0, 0.0, 0.6, 0.7, 1.0] if step == 5 else [0.0] * 4 + [0.0, 1.0]
    return {"left": left, "right": right}


# ---------------------------------------------------------------------------------------- preview

# Illustrative joint travel (rad) from target 1000 (open) to 0 (closed).
FINGER_PROX, FINGER_DIST, THUMB_BEND, THUMB_ROT = 1.45, 1.2, 0.9, 1.3
FINGER_Y = (-0.027, -0.009, 0.009, 0.027)  # little .. index, across the palm


def _hand_xml(side, y0):
    # Palms face -x (the camera), fingers up; thumbs point inward like hands held up to the viewer.
    m = 1 if side == "left" else -1
    fingers = []
    for name, y in zip(DOF_NAMES[:4], FINGER_Y):
        y *= m
        length = 0.045 if name in ("middle", "index") else 0.04
        fingers.append(f"""
      <body name="{side}_{name}_1" pos="0 {y:.3f} 0.05">
        <joint name="{side}_{name}_1" axis="0 -1 0" range="0 {FINGER_PROX}"/>
        <geom type="capsule" fromto="0 0 0 0 0 {length*0.55:.3f}" size="0.0075" rgba="0.85 0.85 0.88 1"/>
        <body name="{side}_{name}_2" pos="0 0 {length*0.55:.3f}">
          <joint name="{side}_{name}_2" axis="0 -1 0" range="0 {FINGER_DIST}"/>
          <geom type="capsule" fromto="0 0 0 0 0 {length*0.45:.3f}" size="0.007" rgba="0.95 0.55 0.15 1"/>
        </body>
      </body>""")
    return f"""
    <body name="{side}_palm" pos="0 {y0} 0.15">
      <geom type="box" size="0.012 0.04 0.05" rgba="0.2 0.2 0.25 1"/>
      {''.join(fingers)}
      <body name="{side}_thumb_0" pos="-0.012 {0.035*m:.3f} -0.02">
        <joint name="{side}_thumb_rotate" axis="0 0 {m}" range="0 {THUMB_ROT}"/>
        <geom type="capsule" fromto="0 0 0 -0.015 {0.015*m:.3f} 0.01" size="0.009" rgba="0.85 0.85 0.88 1"/>
        <body name="{side}_thumb_1" pos="-0.015 {0.015*m:.3f} 0.01">
          <joint name="{side}_thumb_bend" axis="0 0 {m}" range="0 {THUMB_BEND}"/>
          <geom type="capsule" fromto="0 0 0 -0.01 {0.03*m:.3f} 0.01" size="0.0075" rgba="0.95 0.55 0.15 1"/>
        </body>
      </body>
    </body>"""


def preview_xml():
    return f"""<mujoco model="lindy_hands">
  <visual><global offwidth="960" offheight="544"/><headlight ambient="0.4 0.4 0.4" diffuse="0.6 0.6 0.6"/></visual>
  <worldbody>
    <light pos="0 -0.5 1" dir="0 0.5 -1"/>
    <geom type="plane" size="0.5 0.5 0.01" rgba="0.92 0.92 0.92 1"/>
    {_hand_xml("left", -0.09)}
    {_hand_xml("right", 0.09)}
  </worldbody>
</mujoco>"""


class HandPreview:
    """Six targets per hand -> joint angles of the stand-in hands."""

    def __init__(self):
        import mujoco
        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_string(preview_xml())
        self.data = mujoco.MjData(self.model)
        self.adr = {}
        for s in SIDES:
            for n in DOF_NAMES[:4]:
                for k in (1, 2):
                    self.adr[f"{s}_{n}_{k}"] = self.model.joint(f"{s}_{n}_{k}").qposadr[0]
            for n in ("thumb_bend", "thumb_rotate"):
                self.adr[f"{s}_{n}"] = self.model.joint(f"{s}_{n}").qposadr[0]

    def set(self, targets):
        """targets: {side: six 0..1000 or None}; None = hold open."""
        q = self.data.qpos
        for s in SIDES:
            c = [1 - v / 1000 for v in (targets.get(s) or OPEN)]
            for n, k in zip(DOF_NAMES[:4], c[:4]):
                q[self.adr[f"{s}_{n}_1"]] = FINGER_PROX * k
                q[self.adr[f"{s}_{n}_2"]] = FINGER_DIST * k
            q[self.adr[f"{s}_thumb_bend"]] = THUMB_BEND * c[4]
            q[self.adr[f"{s}_thumb_rotate"]] = THUMB_ROT * c[5]
        self.mujoco.mj_kinematics(self.model, self.data)

    def camera(self, cam):
        cam.lookat[:] = (0, 0, 0.18)
        cam.distance, cam.azimuth, cam.elevation = 0.45, 0, -10


def _render_frames(preview, source, seconds, fps):
    import mujoco
    r = mujoco.Renderer(preview.model, 544, 960)
    cam = mujoco.MjvCamera()
    preview.camera(cam)
    for i in range(int(seconds * fps)):
        preview.set(source(i / fps))
        r.update_scene(preview.data, cam)
        yield r.render()


def _stdin_key():
    if os.name == "nt":
        import msvcrt
        if msvcrt.kbhit():
            line = input()
            return line.strip().lower()
        return None
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.readline().strip().lower()
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--demo", action="store_true", help="built-in finger moves instead of the gloves")
    ap.add_argument("--port", type=int, default=rokoko.DEFAULT_PORT)
    ap.add_argument("--actor", help="Rokoko actor name (default: the first with gloves)")
    ap.add_argument("--calibration", default=DEFAULT_CALIBRATION)
    ap.add_argument("--seconds", type=float, default=8.0, help="length of --video / time of --snapshot")
    ap.add_argument("--video", help="save an MP4 instead of opening a window (needs imageio[ffmpeg])")
    ap.add_argument("--snapshot", help="save one PNG instead of opening a window")
    args = ap.parse_args(argv)

    hands = BothHands(args.calibration, actor=args.actor)
    preview = HandPreview()

    if args.video or args.snapshot:
        if not args.demo:
            raise SystemExit("--video/--snapshot need --demo (recorded takes don't hold finger data)")
        source = lambda t: hands.update(glove_frame(demo_curls(t)))
        if args.snapshot:
            frame = list(_render_frames(preview, source, args.seconds, 30))[-1]
            import imageio.v3 as iio
            iio.imwrite(args.snapshot, frame)
            print("Saved", args.snapshot)
        else:
            import imageio.v2 as imageio
            with imageio.get_writer(args.video, fps=30) as w:
                for frame in _render_frames(preview, source, args.seconds, 30):
                    w.append_data(frame)
            print("Saved", args.video)
        return

    import mujoco.viewer
    receiver = None if args.demo else rokoko.StudioReceiver(args.port)
    if receiver:
        print("Listening for Rokoko Studio on UDP %d. o=calibrate open, c=calibrate closed, q=quit (then Enter)"
              % receiver.port)
    t0, last_print, last_frame = time.monotonic(), 0.0, time.monotonic()
    targets = {s: None for s in SIDES}
    with mujoco.viewer.launch_passive(preview.model, preview.data) as v:
        preview.camera(v.cam)
        while v.is_running():
            now = time.monotonic()
            frame = glove_frame(demo_curls(now - t0)) if args.demo else receiver.poll()
            if frame is not None:
                targets, last_frame = hands.update(frame), now
            elif now - last_frame > 0.5:
                targets = {s: None for s in SIDES}  # stream lost: open hands, like the real teleop
            key = None if args.demo else _stdin_key()
            if key in ("o", "c"):
                try:
                    print("calibrated", "open" if key == "o" else "closed", "on",
                          ", ".join(hands.calibrate("open" if key == "o" else "closed")))
                except RuntimeError as e:
                    print(e)
            elif key == "q":
                break
            preview.set(targets)
            v.sync()
            if now - last_print > 1.0:
                print("  " + "   ".join("%s %s: %s" % (s, HAND_MODEL[s], targets[s] or "no glove") for s in SIDES),
                      flush=True)
                last_print = now
            time.sleep(1 / 60)
    if receiver:
        receiver.close()


if __name__ == "__main__":
    main()

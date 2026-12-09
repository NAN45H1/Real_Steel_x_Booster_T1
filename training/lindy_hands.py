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

The preview uses Inspire's own hand model (meshes and joint limits, via dexsuite/dex-urdf), downloaded
once to ~/.cache/lindy_hands; it needs `pip install trimesh` for that first download. Both preview hands
use the same Inspire model; the RH56DTP-2R's tactile skin isn't shown.
To drive the real hands while Lindy follows the suit, see lindy_hands_live.py.
"""
import argparse
import json
import math
import os
import select
import sys
import time
from pathlib import Path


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

# Inspire hand model from dexsuite/dex-urdf (repo MIT; Inspire's CAD meshes CC BY-NC-SA 4.0), pinned to one
# commit and downloaded once into the cache, never committed here. Visual meshes are glTF; MuJoCo gets OBJ.
MODEL_COMMIT = "f5e7132f22108164577fea4c25ef99b5cc0e1900"
MODEL_URL = "https://raw.githubusercontent.com/dexsuite/dex-urdf/%s/robots/hands/inspire_hand/" % MODEL_COMMIT
DEFAULT_CACHE = "~/.cache/lindy_hands"
# URDF joint limits (rad) at target 0 (closed); 1000 (open) is 0 rad. The URDF's mimic joints follow the
# drive joint by these ratios. Treating 0..1000 as linear in angle is our assumption, not Inspire's spec.
FINGER_MAX, THUMB_YAW_MAX, THUMB_PITCH_MAX = 1.47, 1.308, 0.6
FINGER_MIMIC = (1.06399, -0.04545)  # intermediate = a * proximal + b
THUMB_MIMIC = (1.334, 0.667)  # thumb intermediate, distal = k * thumb pitch
URDF_FINGERS = ("pinky", "ring", "middle", "index")  # Inspire DOF order


def _fetch(url):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "lindy-hands"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def hand_urdf(side, cache=DEFAULT_CACHE):
    """Path of a MuJoCo-ready URDF for one Inspire hand (downloading and converting it the first time)."""
    import re
    cache = Path(os.path.expanduser(cache)) / MODEL_COMMIT[:12]
    out = cache / ("%s.urdf" % side)
    if out.exists():
        return out
    import trimesh  # only needed for the one-time glTF -> OBJ conversion
    cache.mkdir(parents=True, exist_ok=True)
    urdf = _fetch(MODEL_URL + "inspire_hand_%s.urdf" % side).decode()
    urdf = re.sub(r"<collision>.*?</collision>", "", urdf, flags=re.S)  # preview only: visuals
    for mesh in sorted(set(re.findall(r'filename="(meshes/visual/[^"]+)\.glb"', urdf))):
        obj = cache / (mesh.split("/")[-1] + ".obj")
        glb = cache / "download.glb"
        glb.write_bytes(_fetch(MODEL_URL + mesh + ".glb"))
        trimesh.load(str(glb), force="mesh").export(str(obj))
        glb.unlink()
        urdf = urdf.replace('filename="%s.glb"' % mesh, 'filename="%s"' % obj.as_posix())
    urdf = re.sub(r"(<robot [^>]*>)", r'\1<mujoco><compiler discardvisual="false" strippath="false"/></mujoco>',
                  urdf, count=1)
    out.write_text(urdf)
    return out


class HandPreview:
    """Both Inspire hands side by side, held up with palms to the camera. set(targets) poses them."""

    def __init__(self, cache=DEFAULT_CACHE):
        import mujoco
        self.mujoco = mujoco
        top = mujoco.MjSpec()
        top.visual.global_.offwidth, top.visual.global_.offheight = 960, 544
        top.worldbody.add_light(pos=[1, 0, 1.2], dir=[-0.7, 0, -0.7])
        top.visual.headlight.ambient, top.visual.headlight.diffuse = [0.35] * 3, [0.6] * 3
        for side, y in (("left", 0.1), ("right", -0.1)):
            hand = mujoco.MjSpec.from_file(str(hand_urdf(side, cache)))
            top.worldbody.add_frame(pos=[0, y, 0]).attach_body(hand.worldbody.first_body(), side + "_", "")
        self.model = top.compile()
        self.data = mujoco.MjData(self.model)
        self.adr = lambda name: self.model.joint(name).qposadr[0]

    def set(self, targets):
        """targets: {side: six 0..1000 or None}; None = open."""
        q = self.data.qpos
        for s in SIDES:
            c = [1 - v / 1000 for v in (targets.get(s) or OPEN)]
            for f, k in zip(URDF_FINGERS, c[:4]):
                q[self.adr("%s_%s_proximal_joint" % (s, f))] = FINGER_MAX * k
                q[self.adr("%s_%s_intermediate_joint" % (s, f))] = FINGER_MIMIC[0] * FINGER_MAX * k + FINGER_MIMIC[1]
            pitch = THUMB_PITCH_MAX * c[4]
            q[self.adr("%s_thumb_proximal_pitch_joint" % s)] = pitch
            q[self.adr("%s_thumb_intermediate_joint" % s)] = THUMB_MIMIC[0] * pitch
            q[self.adr("%s_thumb_distal_joint" % s)] = THUMB_MIMIC[1] * pitch
            q[self.adr("%s_thumb_proximal_yaw_joint" % s)] = THUMB_YAW_MAX * c[5]
        self.mujoco.mj_kinematics(self.model, self.data)

    def camera(self, cam):
        cam.lookat[:] = (0, 0, 0.11)
        cam.distance, cam.azimuth, cam.elevation = 0.42, 180, -10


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

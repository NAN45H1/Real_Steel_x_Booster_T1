"""Dress rehearsal of the first live follow-me run, in MuJoCo, with things going wrong on purpose.

    external/sim-venv/bin/python training/lindy_rehearsal.py <policy folder> <held-out take .npz>... --arms left
    ... --only dropout_long,nan_sensor      # some scenarios only;  --list  shows them all

The exact path the app's /v2 Follow me takes on Lindy, every program unchanged:

    fake Rokoko SDK driver (RGMP over TCP: the 19 suit sensors' quaternions, made from a held-out T1 motion,
    each sensor strapped on at a random angle, the operator facing a random compass heading)
      -> training/rokoko_sdk_stream.py, as a separate process (both calibration poses, then streaming)
      -> a relay standing in for the Wi-Fi to Lindy (loss, lag spikes, stray packets)
      -> training/lindy_live_run.py --go --status (the app's command), with Booster's SDK faked
      -> Lindy in real-time MuJoCo (test_sdk_deploy.World), arms as on the day (--arms)

Each scenario prints one line: how the run ended, Lindy's modes, the most it tilted, whether any motor
command was not a number, and whether that is what should happen. A summary table is written with --out.
"""
import argparse
import io
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lindy_sim2sim as sim  # noqa: E402
sys.path.insert(0, str(sim.DEPLOY))
import rokoko_sdk_stream as sdkstream  # noqa: E402
import test_rokoko_sdk_stream as fakesuit  # noqa: E402
import test_sdk_deploy as fake  # noqa: E402

SUIT_HZ = 100
MOTION_HZ = 50
BLEND = 1.0            # s from standing into the take's first frame
STAND_S, ARMS_S = 5.5, 4.5   # rokoko_sdk_stream's two calibration poses: 3 s countdown + 2 s, 3 s + 1 s
HEIGHT = 1.80
DRIVER_PORT, RELAY_PORT, LINDY_PORT = 12376, 14143, 14243

# The suit's body parts -> the T1 link that moves the same way
LINKS = {"pelvis": "waist_yaw_link", "lower_spine": "trunk", "chest": "trunk"}
for _s in ("left", "right"):
    LINKS.update({_s + "_upper_arm": _s + "_shoulder_roll_link", _s + "_lower_arm": _s + "_elbow_yaw_link",
                  _s + "_upper_leg": _s + "_hip_yaw_link", _s + "_lower_leg": _s + "_knee_pitch_link",
                  _s + "_foot": _s + "_ankle_roll_link"})

# Measured wrist + hand mass past the elbow yaw joint (Mike, 2026-12-05). Geometry as lindy_robot.HANDS.
CUSTOM_MASS = {"left": 1.30, "right": 1.58}
ARMS = {"both": ("left", "right"), "left": ("left",), "stock": ()}


# ------------------------------------------------------------------------------------------ the operator

def straight_link_rotations():
    """World rotation of each T1 link when its body part hangs straight (the suit's calibration pose)."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(sim.REPO / "external/booster_assets/robots/T1/T1_23dof.xml"))
    d = mujoco.MjData(m)
    d.qpos[:] = 0
    d.qpos[3] = 1.0
    d.qpos[m.joint("left_shoulder_roll_joint").qposadr[0]] = -math.pi / 2
    d.qpos[m.joint("right_shoulder_roll_joint").qposadr[0]] = math.pi / 2
    mujoco.mj_forward(m, d)
    return {name: d.xmat[m.body(name).id].reshape(3, 3).copy() for name in set(LINKS.values())}


def quat_matrix_wxyz(q):
    w, x, y, z = q
    return sdkstream.quat_to_matrix([x, y, z, w])


def take_poses(path):
    """The take as suit body-part rotations (body axes, since standing straight), 50 Hz: list of dicts."""
    import mj_env
    motion = mj_env.Motion(path)
    names = list(np.load(path)["body_names"])
    straight = straight_link_rotations()
    poses = []
    for t in range(motion.frames):
        poses.append({seg: quat_matrix_wxyz(motion.body_quat[t, names.index(link)]) @ straight[link].T
                      for seg, link in LINKS.items()})
    return poses


def slerp_pose(a, b, w):
    out = {}
    for k in a:
        rel = R.from_matrix(b[k] @ a[k].T).as_rotvec()
        out[k] = R.from_rotvec(w * rel).as_matrix() @ a[k]
    return out


def fall_pose(base, w):
    """The operator pitching forward, w = 0..1 -> 0..90 deg at the hips, knees giving."""
    out = dict(base)
    bend = fakesuit.rot("y", 90 * w)
    for k in ("pelvis", "lower_spine", "chest"):
        out[k] = bend @ base[k]
    return out


# ------------------------------------------------------------------------------------------ fake driver

class Driver:
    """Rokoko's SDK driver: serves the suit over RGMP, 100 Hz. Stands for calibration, raises both arms
    forward, stands until Lindy follows, then plays the take. `faults` change what it sends."""

    def __init__(self, poses, faults, following, shared, seed=5):
        self.poses, self.faults, self.following, self.shared = poses, faults, following, shared
        self.suit = fakesuit.FakeSuit(seed)
        self.sensors = fakesuit.ALL_SENSORS
        self.server = socket.socket()
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", DRIVER_PORT))
        self.server.listen(1)
        self.stop = threading.Event()
        self.motion_t0 = None
        self.done = threading.Event()
        self.last_send, self.worst_gap = None, 0.0
        self.fired = set()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _pose(self, now, t0):
        stand = {}
        since = now - t0
        if since < STAND_S or self.motion_t0 is None and not self.following.is_set():
            if STAND_S <= since < STAND_S + ARMS_S:
                return fakesuit.ARMS_FORWARD
            return stand
        if self.motion_t0 is None:
            self.motion_t0 = self.shared["t0"].value = now
        m = now - self.motion_t0
        identity = {k: np.eye(3) for k in LINKS}
        if m < BLEND:
            pose = slerp_pose(identity, self.poses[0], m / BLEND)
        else:
            i = (m - BLEND) * MOTION_HZ
            k = int(i)
            if k + 1 >= len(self.poses):
                self.done.set()
                pose = self.poses[-1]
            else:
                pose = slerp_pose(self.poses[k], self.poses[k + 1], i - k)
        f = self.faults.get("fall")
        if f and m - BLEND >= f:
            pose = fall_pose(pose, min(1.0, (m - BLEND - f) / 1.0))
        return pose

    def _once(self, kind, mt):
        if kind in self.faults and mt >= self.faults[kind] and kind not in self.fired:
            self.fired.add(kind)
            return True
        return False

    def motion_time(self, now):
        return None if self.motion_t0 is None else now - self.motion_t0 - BLEND

    def _serve(self):
        conn, _ = self.server.accept()
        conn.sendall(fakesuit.frame(sdkstream.STREAM_DEFINITION, json.dumps(
            fakesuit.definition(5, "Smartsuit Pro II", self.sensors)).encode()))
        t0 = time.monotonic()
        n = 0
        backlog = []
        try:
            while not self.stop.is_set():
                now = time.monotonic()
                quats = self.suit.frame(self._pose(now, t0))
                mt = self.motion_time(now)
                f = self.faults
                send = True
                if mt is not None:
                    for kind in ("pause", "stall"):
                        if kind in f and f[kind][0] <= mt < f[kind][0] + f[kind][1]:
                            send = False
                            if kind == "stall":
                                backlog.append(fakesuit.data(5, n, self.sensors, quats))
                    if self._once("nan", mt):
                        quats["left_lower_arm_sensor"] = np.full(4, np.nan)
                    if self._once("zero", mt):
                        quats["left_upper_arm_sensor"] = np.zeros(4)
                    if "flip" in f and f["flip"] <= mt < f["flip"] + 0.03:
                        x, y, z, w = quats["right_upper_arm_sensor"]
                        quats["right_upper_arm_sensor"] = np.array([w, -z, y, -x])   # turned 180 deg about x
                    if "disconnect" in f and mt >= f["disconnect"]:
                        conn.sendall(fakesuit.frame(sdkstream.DEVICE_DISCONNECT, (5).to_bytes(4, "little")))
                        self.stop.wait()
                        break
                if send:
                    for b in backlog:
                        conn.sendall(b)
                    backlog = []
                    conn.sendall(fakesuit.data(5, n, self.sensors, quats))
                    if self.last_send is not None and mt is not None:
                        self.worst_gap = self.shared["driver_gap"].value = max(self.worst_gap, now - self.last_send)
                    self.last_send = now
                n += 1
                time.sleep(max(0.0, t0 + n / SUIT_HZ - time.monotonic()))
        except OSError:
            pass
        finally:
            conn.close()
            self.server.close()


# ------------------------------------------------------------------------------------------ Wi-Fi relay

class Relay:
    """UDP from the streamer to Lindy's port, with the Wi-Fi's faults."""

    def __init__(self, faults, driver):
        self.faults, self.driver = faults, driver
        self.inp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.inp.bind(("127.0.0.1", RELAY_PORT))
        self.inp.settimeout(0.01)
        self.out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.stop = threading.Event()
        self.rng = np.random.default_rng(1)
        self.sent_once = set()
        self.last_in, self.worst_gap = None, 0.0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _send(self, p):
        self.out.sendto(p, ("127.0.0.1", LINDY_PORT))

    def _once(self, kind, mt, packet):
        if kind in self.faults and mt >= self.faults[kind] and kind not in self.sent_once:
            self.sent_once.add(kind)
            return True
        return False

    def _run(self):
        held = []
        f = self.faults
        while not self.stop.is_set():
            try:
                p, _ = self.inp.recvfrom(1 << 17)
            except socket.timeout:
                p = None
            mt = self.driver.motion_time(time.monotonic())
            if p is None:
                continue
            now = time.monotonic()
            if self.last_in is not None and mt is not None:
                self.worst_gap = self.driver.shared["relay_gap"].value = max(self.worst_gap, now - self.last_in)
            self.last_in = now
            if mt is not None:
                if "loss" in f and f["loss"][0] <= mt < f["loss"][0] + f["loss"][1] and self.rng.random() < f["loss"][2]:
                    continue
                if "lag" in f and f["lag"][0] <= mt < f["lag"][0] + f["lag"][1]:
                    held.append(p)
                    continue
                # a stray or broken packet in place of a real one: it is the newest Lindy reads
                if self._once("garbage", mt, p):
                    p = b"\x8b\x00\xffnot json at all"
                elif self._once("truncated", mt, p):
                    p = p[:len(p) // 2]
                elif self._once("other_actor", mt, p):
                    p = json.dumps({"scene": {"actors": [{"name": "gloves", "body": {}}]}}).encode()
                elif self._once("nan_bones", mt, p):
                    p = p.replace(b'"x": ', b'"x": NaN, "_x": ', 1)
            for h in held:
                self._send(h)
            held = []
            self._send(p)

    def close(self):
        self.stop.set()
        self.thread.join(1.0)
        self.inp.close()
        self.out.close()


def suit_side(poses, faults, following, shared, stop):
    """The laptop: fake driver and Wi-Fi relay, in their own process (as on the day; and the runner's
    threads must not slow them down)."""
    driver = Driver(poses, faults, following, shared)
    relay = Relay(faults, driver)
    stop.wait()
    driver.stop.set()
    relay.close()


def motion_time(shared):
    t0 = shared["t0"].value
    return None if t0 == 0.0 else time.monotonic() - t0 - BLEND


# ------------------------------------------------------------------------------------------ Lindy

def lindy_model(arms):
    """T1 with the custom wrist + hand mass on the given arms (measured masses, lindy_robot's geometry)."""
    import mujoco
    import lindy_robot as lr
    spec = mujoco.MjSpec.from_file(str(lr.STOCK))
    h = lr.HANDS
    for side in ARMS[arms]:
        sign = 1.0 if side == "left" else -1.0
        mass = CUSTOM_MASS[side]
        body = spec.body(side + "_elbow_yaw_link").add_body(name=side + "_inspire_hand", pos=[0, sign * h["mount"], 0])
        body.mass = mass
        body.ipos = [0.0, sign * h["com"], 0.0]
        a, b, c = h["thickness"], h["length"], h["width"]
        body.inertia = [mass / 12 * (b * b + c * c), mass / 12 * (a * a + c * c), mass / 12 * (a * a + b * b)]
        body.explicitinertial = True
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[a / 2, b / 2, c / 2], pos=[0, sign * b / 2, 0],
                      contype=1, conaffinity=1, density=0)
    path = lr.T1_DIR / ("T1_23dof_rehearsal_%s.xml" % arms)   # next to the stock model: mesh paths resolve
    path.write_text(spec.to_xml())
    return path


class Watch:
    """Wraps World.command: counts motor commands that are not numbers, and the biggest target jump."""

    def __init__(self, world):
        self.bad = 0
        self.jump = 0.0
        self.prev = None
        real = world.command

        def command(cmd):
            q = np.array([m.q for m in cmd.motor_cmd])
            if not np.all(np.isfinite(q)):
                self.bad += 1
                q = np.nan_to_num(q)
                for m, v in zip(cmd._motors, q):
                    m.q = float(v)
            if self.prev is not None:
                self.jump = max(self.jump, float(np.abs(q - self.prev).max()))
            self.prev = q
            real(cmd)
        world.command = command


class DeadStdout(io.TextIOBase):
    """What print() meets once the app that started the run is gone: its terminal (pty) reads EIO."""

    def __init__(self, inner, when):
        self.inner, self.when = inner, when

    def write(self, t):
        if self.when.is_set():
            raise OSError(5, "Input/output error")
        return self.inner.write(t)

    def flush(self):
        if self.when.is_set():
            raise OSError(5, "Input/output error")
        self.inner.flush()


# ------------------------------------------------------------------------------------------ scenarios

# name: (take index or None for the first, faults, expected ending)
#   faults' times are seconds into the take (after the 1 s blend from standing)
#   endings: "time" = ran to --seconds then Walking; "walking" = handed back to Walking early (suit lost);
#            "damping" = safety stop to Damping (Lindy tilting); "stop" = Ctrl-C (app's Stop) then Walking
SCENARIOS = {
    "clean":         ({}, "time"),
    "dropout_short": ({"pause": (3.0, 0.15)}, "time"),
    "dropout_long":  ({"pause": (3.0, 0.6)}, "walking"),
    "wifi_loss_30":  ({"loss": (2.0, 3.0, 0.3)}, "time"),
    "lag_spike_150": ({"lag": (3.0, 0.15)}, "time"),
    "lag_spike_400": ({"lag": (3.0, 0.4)}, "walking"),
    "suit_stall":    ({"stall": (3.0, 0.2)}, "time"),
    "dropout_200":   ({"pause": (3.0, 0.2)}, "time"),
    "nan_sensor":    ({"nan": 3.0}, "time"),
    "zero_quat":     ({"zero": 3.0}, "time"),
    "flip_sensor":   ({"flip": 3.0}, "time"),
    "garbage_pkt":   ({"garbage": 3.0}, "time"),
    "truncated_pkt": ({"truncated": 3.0}, "time"),
    "other_actor":   ({"other_actor": 3.0}, "time"),
    "nan_bones":     ({"nan_bones": 3.0}, "time"),
    "suit_unplug":   ({"disconnect": 3.0}, "walking"),
    "operator_falls": ({"fall": 3.0}, "damping"),
    "app_stop":      ({"sigint": 3.0}, "stop"),
    "app_dies":      ({"app_dies": 2.0}, "walking"),
}


def run_scenario(name, policy, take, arms, seconds, log_dir):
    import lindy_live_run as lr
    faults, expect = SCENARIOS[name] if name in SCENARIOS else ({}, "time")
    import multiprocessing as mp
    poses = take_poses(take)
    following, stop_suit = mp.Event(), mp.Event()
    shared = {k: mp.Value("d", 0.0) for k in ("t0", "driver_gap", "relay_gap")}
    laptop = mp.Process(target=suit_side, args=(poses, faults, following, shared, stop_suit), daemon=True)
    laptop.start()
    time.sleep(0.5)
    log = open(log_dir / ("%s_streamer.log" % name), "w")
    streamer = subprocess.Popen([sys.executable, str(HERE / "rokoko_sdk_stream.py"), "--height", str(HEIGHT),
                                 "--driver", "127.0.0.1:%d" % DRIVER_PORT, "--to", "127.0.0.1:%d" % RELAY_PORT],
                                stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1"))
    t0 = time.monotonic()
    while "Streaming to" not in (log_dir / ("%s_streamer.log" % name)).read_text():
        if streamer.poll() is not None or time.monotonic() - t0 > 20:
            raise RuntimeError("streamer did not start: " + (log_dir / ("%s_streamer.log" % name)).read_text())
        time.sleep(0.1)

    cfg = sim.load_task(ghost=False)
    cfg.robot.mjcf_path = str(lindy_model(arms))
    sdk = fake.FakeSdk(())
    sdk.world = fake.World(cfg, None)
    watch = Watch(sdk.world)
    lag = {"worst": 0.0}

    def sim_clock():   # how far MuJoCo falls behind the wall clock (it should run in real time)
        while sdk.world.cb is None:
            time.sleep(0.01)
        w0, s0 = time.monotonic(), sdk.world.t
        while sdk.world.running:
            lag["worst"] = max(lag["worst"], (time.monotonic() - w0) - (sdk.world.t - s0))
            time.sleep(0.01)
    threading.Thread(target=sim_clock, daemon=True).start()
    reset = lr.LivePolicy.reset
    started = {}

    def reset_and_go(pol, rpy):
        reset(pol, rpy)
        started["t"] = time.monotonic()
        following.set()

    dead = threading.Event()
    timers = []
    if "sigint" in faults or "app_dies" in faults:
        def arm():
            following.wait()
            t = faults.get("sigint", faults.get("app_dies"))
            while motion_time(shared) is None or motion_time(shared) < t:
                time.sleep(0.01)
            if "sigint" in faults:
                os.kill(os.getpid(), signal.SIGINT)
            else:
                dead.set()
        timers.append(threading.Thread(target=arm, daemon=True))
        timers[-1].start()

    out = io.StringIO()
    real = sys.stdout
    sys.stdout = DeadStdout(out, dead)
    status = log_dir / ("%s_status.json" % name)
    error = None
    try:
        ppid = os.getppid()
        with mock.patch.object(lr.LivePolicy, "reset", reset_and_go), \
                mock.patch.object(lr, "parent_pid", lambda: 1 if dead.is_set() else ppid):
            code = lr.main([str(policy), "--seconds", str(seconds), "--go", "--port", str(LINDY_PORT),
                            "--status", str(status)], sdk=sdk, lines=io.StringIO(""))
    except BaseException as e:   # what the app would see: the program died
        code, error = None, "%s: %s" % (type(e).__name__, e)
    finally:
        dead.clear()
        sys.stdout = real
    ended_mode = sdk.world.mode
    tilt_run = sdk.world.max_tilt
    followed = time.monotonic() - started["t"] if "t" in started else 0.0
    time.sleep(2.0)   # Lindy after the run: does it stay up?
    sdk.world.close()
    stop_suit.set()
    laptop.join(3)
    streamer.send_signal(signal.SIGINT)
    try:
        streamer.wait(3)
    except subprocess.TimeoutExpired:
        streamer.kill()
    log.close()
    text = out.getvalue()
    (log_dir / ("%s_runner.log" % name)).write_text(text + ("\nERROR " + error if error else ""))
    m = re.search(r"followed the motion to (\d+\.\d+) rad", text)
    if error:
        ending = "crashed"
    elif "SAFETY STOP" in text:
        ending = "damping"
    elif "Ctrl-C" in text:
        ending = "stop"
    elif "Suit stream lost" in text or "No suit stream" in text or "stopped: suit stream lost" in text:
        ending = "walking"
    else:   # the run's own output may be gone (app_dies): its status file still says why it ended
        try:
            lost = json.loads(status.read_text()).get("stream_lost")
        except (OSError, ValueError):
            lost = None
        ending = "walking" if lost else "time"
        text += "\nSuit stream lost (%s) [from the status file]" % lost if lost else ""
    ok = ending == expect and watch.bad == 0 and ended_mode in ("Walking", "Damping")
    reason = re.search(r"(SAFETY STOP[^\n]*|Suit stream lost \([^)]*\)|stopped: [^\n]*)", text)
    return {"scenario": name, "take": Path(take).stem, "arms": arms, "ok": ok, "expected": expect, "ending": ending,
            "lindy_mode_after": ended_mode, "modes": sdk.modes, "exit": code, "error": error,
            "followed_s": round(followed, 1), "tracking_rad": float(m.group(1)) if m else None,
            "max_tilt_deg": round(math.degrees(tilt_run), 1),
            "tilt_after_deg": round(math.degrees(sdk.world.max_tilt), 1), "nan_commands": watch.bad,
            "biggest_target_jump_rad": round(watch.jump, 3), "driver_gap_s": round(shared["driver_gap"].value, 3),
            "relay_gap_s": round(shared["relay_gap"].value, 3), "sim_behind_s": round(lag["worst"], 3), "why": reason.group(1) if reason else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", nargs="?", help="general policy folder with follow_check.json")
    ap.add_argument("takes", nargs="*", help="held-out .npz takes: 'clean' runs on each, the rest on the first")
    ap.add_argument("--arms", choices=sorted(ARMS), default="left", help="Lindy's custom wrists on the day")
    ap.add_argument("--seconds", type=float, default=10.0, help="--seconds for the runner (as the checklist)")
    ap.add_argument("--only", help="comma-separated scenario names")
    ap.add_argument("--out", help="write the results here (JSON lines)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.list:
        for k, (f, e) in SCENARIOS.items():
            print("%-15s expect %-8s %s" % (k, e, f))
        return 0
    if not args.policy or not args.takes:
        ap.error("give a policy folder and at least one take")
    names = args.only.split(",") if args.only else list(SCENARIOS)
    jobs = [("clean", t) for t in args.takes] if "clean" in names else []
    jobs += [(n, args.takes[0]) for n in names if n != "clean"]
    log_dir = Path(tempfile.mkdtemp(prefix="rehearsal_"))
    print("logs: %s" % log_dir, flush=True)
    results = []
    for name, take in jobs:
        r = run_scenario(name, args.policy, take, args.arms, args.seconds, log_dir)
        results.append(r)
        print("%-4s %-15s %-34s ended %-8s (want %-7s) mode %-8s up %4.1fs tilt %5.1f/%5.1f  track %s  nan %d  %s"
              % ("OK" if r["ok"] else "FAIL", name, r["take"], r["ending"], r["expected"], r["lindy_mode_after"],
                 r["followed_s"], r["max_tilt_deg"], r["tilt_after_deg"], r["tracking_rad"], r["nan_commands"], r["why"] or r["error"] or ""),
              "gaps driver %.3f relay %.3f sim behind %.3f" % (r["driver_gap_s"], r["relay_gap_s"], r["sim_behind_s"]),
              flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(r) + "\n")
    print("%d of %d as they should be" % (sum(r["ok"] for r in results), len(results)))
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())

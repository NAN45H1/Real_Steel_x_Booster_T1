"""Lindy behind one small interface for the control app: the real T1 (Booster's Python SDK) or a MuJoCo T1.

Both have the same methods:
    state() -> dict            mode, battery, tilt, ... for the phone
    set_mode(name)             "damping" | "prepare" | "walking" | "custom"
    move(vx, vy, vyaw)         walking velocity (m/s, m/s, rad/s)
    head(pitch, yaw)           head angles (rad)
    action(name)               see ACTIONS
    estop()                    Damping mode at once (Lindy goes limp)
A refused command raises RobotError with a message for the phone.
"""
import math
import sys
import threading
import time
from pathlib import Path

TRAINING = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING))

MODES = ("damping", "prepare", "walking", "custom")
# Upper-body dances and gestures, booster_robotics_sdk DanceId (b1_loco_api.hpp). Supported on K1 | T1.
DANCES = {
    "new_year": "kNewYear", "nezha": "kNezha", "towards_future": "kTowardsFuture",
    "dabbing": "kDabbingGesture", "ultraman": "kUltramanGesture", "respect": "kRespectGesture",
    "cheering": "kCheeringGesture", "lucky_cat": "kLuckyCatGesture", "stop": "kStop",
}
ACTIONS = ("wave_start", "wave_stop", "handshake_start", "handshake_stop", "get_up", "lie_down") + \
    tuple("dance_" + d for d in DANCES)
# Hard caps on walking speed (m/s, m/s, rad/s): booster_deploy's T1 walking task allows 1.0 each.
# The phone's speed settings (lindy_app.py) choose a lower top speed inside these.
MAX_VX, MAX_VY, MAX_VYAW = 1.0, 1.0, 1.0
# SDK joint order (b1_api_const.hpp JointIndex), as booster_deploy's T1 config lists it.
JOINTS = ("head yaw", "head pitch",
          "L shoulder pitch", "L shoulder roll", "L elbow pitch", "L elbow yaw",
          "R shoulder pitch", "R shoulder roll", "R elbow pitch", "R elbow yaw",
          "waist yaw",
          "L hip pitch", "L hip roll", "L hip yaw", "L knee", "L ankle pitch", "L ankle roll",
          "R hip pitch", "R hip roll", "R hip yaw", "R knee", "R ankle pitch", "R ankle roll")
# Head camera, JPEG, as in booster_robotics_sdk_python's sensor_msgs example.
CAMERA_TOPIC = "rt/booster/camera/color/image_raw/compressed"
# Head limits (rad) from T1_23dof.urdf: yaw +-1.309, pitch -0.35..0.96.
HEAD_PITCH, HEAD_YAW = (-0.35, 0.96), (-1.309, 1.309)
TILT_WARN = 0.6  # rad, as lindy_deploy.py / t1_arm_follow.py


class RobotError(Exception):
    pass


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def check_mode(name):
    if name not in MODES:
        raise RobotError("unknown mode %r" % name)


def check_action(name):
    if name not in ACTIONS:
        raise RobotError("unknown action %r" % name)


# -- the real robot ---------------------------------------------------------------------------------

class RealLindy:
    """Lindy through booster_robotics_sdk_python (pip install booster_robotics_sdk_python). Runs on Lindy."""

    kind = "robot"

    def __init__(self, net="127.0.0.1", sdk=None):
        if sdk is None:
            import booster_robotics_sdk_python as sdk  # only on the robot
        self.sdk = sdk
        sdk.ChannelFactory.Instance().Init(0, net)
        self.client = sdk.B1LocoClient()
        self.client.Init()
        self._lock = threading.Lock()
        self._low = self._battery = None
        self._low_at = self._battery_at = None
        self.low_sub = sdk.B1LowStateSubscriber(self._on_low)
        self.low_sub.InitChannel()
        self.battery_sub = sdk.B1BatteryStateSubscriber(self._on_battery)
        self.battery_sub.InitChannel()
        self._jpeg = None
        self.camera_sub = sdk.CompressedImageSubscriber(self._on_camera, CAMERA_TOPIC)
        self.camera_sub.InitChannel()
        self.info = self._call("GetRobotInfo")
        self._status, self._status_at, self._status_error = None, 0.0, None

    def _on_low(self, msg):
        rpy = tuple(msg.imu_state.rpy)
        joints = [(m.q, m.temperature, m.tau_est) for m in msg.motor_state_serial]
        with self._lock:
            self._low, self._low_at = (rpy, joints), time.monotonic()

    def _on_battery(self, msg):
        with self._lock:
            self._battery, self._battery_at = (msg.soc, msg.voltage, msg.current), time.monotonic()

    def _on_camera(self, msg):
        if "jpeg" in msg.format.lower() or "jpg" in msg.format.lower():
            self._jpeg = bytes(msg.data)

    def _call(self, name, *args):
        try:
            r = getattr(self.client, name)(*args)
        except Exception as e:  # the SDK raises on a refused or failed request
            raise RobotError("%s failed: %s" % (name, e)) from e
        if isinstance(r, int) and r != 0:  # older SDKs return a status code instead
            raise RobotError("%s failed with code %d" % (name, r))
        return r

    def state(self):
        now = time.monotonic()
        if now - self._status_at > 1.0:  # GetStatus is an RPC: at most once a second
            self._status_at = now
            try:
                self._status, self._status_error = self._call("GetStatus"), None
            except RobotError as e:
                self._status, self._status_error = None, str(e)
        with self._lock:
            low, low_at, battery, battery_at = self._low, self._low_at, self._battery, self._battery_at
        s = {"kind": self.kind, "name": getattr(self.info, "name", ""), "version": getattr(self.info, "version", ""),
             "mode": None, "body_control": None, "actions": None, "error": self._status_error,
             "battery": None, "voltage": None, "current": None, "roll": None, "pitch": None, "max_temp": None,
             "joints": None, "state_age": None if low_at is None else now - low_at}
        if self._status is not None:
            s["mode"] = _mode_name(self._status.current_mode)
            s["body_control"] = _enum_name(self._status.current_body_control)
            s["actions"] = [_enum_name(a) for a in self._status.current_actions]
        if battery is not None:
            s["battery"], s["voltage"], s["current"] = battery
        if low is not None:
            (roll, pitch, _), joints = low
            s["roll"], s["pitch"] = roll, pitch
            s["joints"] = [{"name": n, "q": q, "temp": t, "torque": tau} for n, (q, t, tau) in zip(JOINTS, joints)]
            s["max_temp"] = max((t for _, t, _ in joints), default=None)
        return s

    def set_mode(self, name):
        check_mode(name)
        self._call("ChangeMode", getattr(self.sdk.RobotMode, "k" + name.capitalize()))

    def move(self, vx, vy, vyaw):
        self._call("Move", clamp(vx, -MAX_VX, MAX_VX), clamp(vy, -MAX_VY, MAX_VY), clamp(vyaw, -MAX_VYAW, MAX_VYAW))

    def head(self, pitch, yaw):
        self._call("RotateHead", clamp(pitch, *HEAD_PITCH), clamp(yaw, *HEAD_YAW))

    def action(self, name):
        check_action(name)
        hand = self.sdk.HandAction
        if name.startswith("dance_"):
            self._call("Dance", getattr(self.sdk.DanceId, DANCES[name[len("dance_"):]]))
        elif name == "get_up":
            self._call("GetUp")
        elif name == "lie_down":
            self._call("LieDown")
        else:  # kHandOpen starts a hand gesture, kHandClose stops it (b1_api_const.hpp)
            what, on = name.split("_")
            self._call("WaveHand" if what == "wave" else "Handshake", hand.kHandOpen if on == "start" else hand.kHandClose)

    def estop(self):
        self._call("ChangeMode", self.sdk.RobotMode.kDamping)

    def frame(self):
        """Latest head-camera picture as JPEG bytes (None until Lindy publishes one)."""
        return self._jpeg

    def close(self):
        self.low_sub.CloseChannel()
        self.battery_sub.CloseChannel()
        self.camera_sub.CloseChannel()


def _enum_name(v):
    return getattr(v, "name", str(v))


def _mode_name(v):
    """RobotMode.kWalking -> "walking"."""
    name = _enum_name(v)
    return name[1:].lower() if name.startswith("k") else name


# -- MuJoCo -----------------------------------------------------------------------------------------

class SimLindy:
    """A T1 in MuJoCo that answers like Lindy. Runs on any PC with `setup_env.py sim`.

    Walking and standing use Booster's own T1 walking policy (booster_deploy t1_walk.pt), so the
    joystick drives a real physics robot. Prepare and Custom stand on that same policy with zero
    velocity (Booster's Prepare is its own standing controller; we don't have it). Damping lets the
    joints go: the robot falls, as Lindy would outside the gantry. Booster's built-in gestures,
    dances, get up and lie down live in Lindy's firmware, so they are refused here. play() runs one
    of our motion policies in this same simulation.
    """

    kind = "sim"
    FALLEN_HEIGHT = 0.40  # m of trunk height; standing is ~0.65
    RENDER_EVERY = 5      # policy steps between camera frames (50 Hz policy -> 10 fps)

    def __init__(self, render=True):
        import lindy_sim2sim as sim
        sys.path.insert(0, str(sim.DEPLOY))
        import importlib
        importlib.import_module("tasks.locomotion.robots.t1")  # registers t1_walk
        from booster_deploy.utils.registry import get_task
        self._sim = sim
        self.walk_cfg = get_task("t1_walk")
        self.walk_cfg.policy.device = "cpu"
        self.walker = _make_controller(self.walk_cfg)
        self.active = self.walker
        self.mode = "prepare"
        self.head_target = (0.0, 0.0)
        self.playing = None      # {"name", "steps", "done"} while a motion policy plays
        self.message = None      # last thing that happened on its own (fell, motion ended)
        self.render = render
        self._jpeg = None
        self._lock = threading.Lock()
        self._running = True
        self.reset()
        self._thread = threading.Thread(target=self._loop, name="sim_lindy", daemon=True)
        self._thread.start()

    # -- commands --

    def state(self):
        with self._lock:
            d = self.active.mj_data
            x, y, z = (float(v) for v in d.qpos[:3])
            roll, pitch = _roll_pitch(d.qpos[3:7])
            return {"kind": self.kind, "name": "Virtual Lindy", "version": "MuJoCo", "mode": self.mode,
                    "body_control": "motion policy" if self.playing else None, "actions": None, "error": None,
                    "battery": None, "voltage": None, "current": None, "roll": roll, "pitch": pitch,
                    "max_temp": None, "state_age": 0.0,
                    "joints": [{"name": n, "q": float(q), "temp": None, "torque": float(tau)}
                               for n, q, tau in zip(JOINTS, d.qpos[7:], d.qfrc_actuator[6:])], "height": z, "position": [x, y],
                    "fallen": z < self.FALLEN_HEIGHT, "playing": self.playing, "message": self.message}

    def set_mode(self, name):
        check_mode(name)
        with self._lock:
            if self.playing:
                raise RobotError("a motion is playing; stop it first")
            if name != "damping" and self._fallen():
                raise RobotError("Lindy is on the ground. Use Reset sim (on Lindy: Get up).")
            if name != "damping" and self.mode == "damping":
                self._start_walker()
            self.mode = name
            self.walker.vel_command.lin_vel_x = self.walker.vel_command.lin_vel_y = 0.0
            self.walker.vel_command.ang_vel_yaw = 0.0

    def move(self, vx, vy, vyaw):
        with self._lock:
            if self.mode != "walking" or self.playing:
                if vx or vy or vyaw:
                    raise RobotError("walk needs Walking mode")
                return
            c = self.walker.vel_command
            c.lin_vel_x, c.lin_vel_y = clamp(vx, -MAX_VX, MAX_VX), clamp(vy, -MAX_VY, MAX_VY)
            c.ang_vel_yaw = clamp(vyaw, -MAX_VYAW, MAX_VYAW)

    def head(self, pitch, yaw):
        with self._lock:
            self.head_target = (clamp(pitch, *HEAD_PITCH), clamp(yaw, *HEAD_YAW))

    def action(self, name):
        check_action(name)
        raise RobotError("%s is built into Lindy's firmware; it only works on the robot" % name)

    def estop(self):
        with self._lock:
            self.playing = None
            self._activate(self.walker)
            self.mode = "damping"

    def reset(self):
        """Stand Lindy back up at the origin, in Prepare mode."""
        import mujoco
        import numpy as np
        with self._lock:
            self.playing = None
            self.message = None
            self._activate(self.walker)
            d, m, cfg = self.walker.mj_data, self.walker.mj_model, self.walk_cfg
            mujoco.mj_resetData(m, d)
            d.qpos[:] = np.concatenate([cfg.mujoco.init_pos, cfg.mujoco.init_quat,
                                        self.walker.robot.default_joint_pos.numpy()])
            mujoco.mj_forward(m, d)
            self.head_target = (0.0, 0.0)
            self._start_walker()
            self.mode = "prepare"

    def play(self, folder=None, seconds=None):
        """Play a motion policy (default: Booster's T1 dance) from where Lindy stands; then back to Walking."""
        policy = motion = None
        if folder is not None:
            policy, motion = self._sim.find_policy(folder)
        cfg = self._sim.load_task(policy, motion, ghost=False)
        if seconds is not None:
            cfg.policy.motion_frame_range = (0, max(1, int(round(seconds / cfg.policy_dt))))
        player = _make_controller(cfg)
        with self._lock:
            if self.mode == "damping":
                raise RobotError("stand Lindy up first (Prepare)")
            if self._fallen():
                raise RobotError("Lindy is on the ground")
            self._activate(player)
            player.update_state()
            player.start()
            self.mode = "custom"
            self.playing = {"name": Path(folder).name if folder else "Booster T1 dance", "steps": 0,
                            "seconds": float(player.policy.motion.time_step_total) * cfg.policy_dt
                            if seconds is None else seconds}
            self.message = None

    def stop_play(self):
        with self._lock:
            if self.playing:
                self._end_play("stopped")

    def frame(self):
        """Latest camera picture as JPEG bytes (None before the first one)."""
        return self._jpeg

    def close(self):
        self._running = False
        self._thread.join(timeout=2)

    # -- simulation loop --

    def _fallen(self):
        return float(self.active.mj_data.qpos[2]) < self.FALLEN_HEIGHT

    def _activate(self, controller):
        """Hand the robot's physical state to another controller (they each own a MuJoCo copy)."""
        if controller is self.active:
            return
        a, b = self.active.mj_data, controller.mj_data
        b.qpos[:], b.qvel[:] = a.qpos, a.qvel
        import mujoco
        mujoco.mj_forward(controller.mj_model, b)
        self.active = controller

    def _start_walker(self):
        self.walker.update_state()
        self.walker.start()

    def _end_play(self, why):
        self.message = "%s: %s" % (self.playing["name"], why)
        self.playing = None
        self._activate(self.walker)
        self._start_walker()
        self.mode = "walking"

    def step(self):
        """One 50 Hz policy step. The loop thread calls it; tests may too."""
        with self._lock:
            c = self.active
            c.update_state()
            if self.mode == "damping":
                d, m = c.mj_data, c.mj_model
                kd = self.walker.robot.joint_damping.numpy()
                for _ in range(c.decimation):
                    d.ctrl[:] = -kd * d.qvel[6:]
                    _mj_step(m, d)
            else:
                targets = c.policy_step()
                if c is self.walker:
                    targets = targets.clone()
                    targets[0], targets[1] = self.head_target[1], self.head_target[0]  # head yaw, head pitch
                c.ctrl_step(targets)
                if self.playing:
                    self.playing["steps"] += 1
                    total = int(round(self.playing["seconds"] / c.cfg.policy_dt))
                    if not c.is_running:
                        self._end_play("booster_deploy's safety stop (trunk more than 60 deg off the motion)")
                    elif self.playing["steps"] >= total + int(round(self._sim.EXTRA_SECONDS / c.cfg.policy_dt)):
                        self._end_play("finished")
                elif not c.is_running:  # the walking policy's own fall detection stopped it
                    self.mode = "damping"
                    self.message = "Lindy fell; the walking policy let go"
            if self._fallen() and self.mode != "damping" and not self.playing:
                self.mode = "damping"
                self.message = "Lindy fell"
            if self.playing and self._fallen():
                self._end_play("fell")
                self.mode = "damping"

    def _loop(self):
        renderer = None
        n = 0
        dt = self.walk_cfg.policy_dt
        next_t = time.monotonic()
        while self._running:
            self.step()
            n += 1
            if self.render and n % self.RENDER_EVERY == 0:
                if renderer is None:
                    renderer = _Camera()
                with self._lock:
                    renderer.update(self.active.mj_model, self.active.mj_data)
                self._jpeg = renderer.jpeg()
            next_t += dt
            time.sleep(max(0.0, next_t - time.monotonic()))
            if time.monotonic() - next_t > 0.5:  # fell far behind (slow PC): don't try to catch up
                next_t = time.monotonic()


def _make_controller(cfg):
    from booster_deploy.controllers.mujoco_controller import MujocoController

    class AppController(MujocoController):
        def update_vel_command(self):
            pass  # booster_deploy reads stdin here; the app sets vel_command directly

    return AppController(cfg)


def _mj_step(m, d):
    import mujoco
    mujoco.mj_step(m, d)


def _roll_pitch(q):
    w, x, y, z = (float(v) for v in q)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(clamp(2 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


class _Camera:
    """Off-screen picture of the robot from a camera that follows it."""

    def __init__(self, width=480, height=360):
        self.width, self.height = width, height
        self.renderer = None
        self.cam = None
        self.pixels = None

    def update(self, model, data):
        import mujoco
        if self.renderer is None:
            self.renderer = mujoco.Renderer(model, self.height, self.width)
            self.cam = mujoco.MjvCamera()
            self.cam.distance, self.cam.azimuth, self.cam.elevation = 2.6, 150.0, -15.0
        self.cam.lookat[:] = data.qpos[:3]
        self.cam.lookat[2] = 0.55
        self.renderer.update_scene(data, camera=self.cam)
        self.pixels = self.renderer.render()

    def jpeg(self):
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(self.pixels).save(buf, format="JPEG", quality=75)
        return buf.getvalue()

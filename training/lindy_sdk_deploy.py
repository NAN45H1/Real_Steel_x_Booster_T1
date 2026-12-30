"""Run a whole-body policy on Lindy through Booster's SDK, for firmware older than 1.7.2. Runs ON the robot.

    python3 training/lindy_sdk_deploy.py --hold-only 5                          # first: Custom mode, prepare pose, 5 s, back
    python3 training/lindy_sdk_deploy.py training/policies/boxing_t1 --seconds 5  # a policy we trained, first 5 s
    python3 training/lindy_sdk_deploy.py --seconds 5                              # Booster's trained T1 dance
    python3 training/lindy_sdk_deploy.py training/policies/boxing_t1 --seconds 5 --go  # no prompts: the app's Play

Why: booster_deploy (lindy_deploy.py) needs Booster's ROS RPC service and /low_state, which only firmware 1.7.2
and newer have. This runs the same policy code (booster_deploy's BeyondMimic policy and our LindyPolicy, unchanged),
but reads Lindy and sends joint targets through Booster's public SDK (booster_robotics_sdk_python): rt/low_state in,
LowCmd on rt/joint_ctrl out, ChangeMode for the modes. No ROS needed.

What happens (booster_deploy's standing flow):
  1. Safety prompt: type yes.
  2. x (Enter; the app's x button): hold where Lindy is, Custom mode, then 1 s to the prepare pose.
  3. r (Enter; the app's r button): the policy plays the motion, then holds the last frame for HOLD_SECONDS.
  4. At the end, on Ctrl-C, on an error or when the app closes: Walking mode (or Prepare, then Damping, if Lindy refuses). It prints the mode
     Lindy really ended in.

Safety, from the moment Custom mode is asked for until the end, in its own thread: IMU roll or pitch over
TILT_LIMIT, no rt/low_state for STATE_TIMEOUT, or not 23 joints -> stop sending and Damping mode at once.
Every joint target stays inside the joint limits; only policies that passed `lindy_sim2sim.py check` run.
The remote's X / A are not read (on firmware 1.6.2 its service is broken); use x / r.
"""
import argparse
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path

import lindy_deploy as dep
import lindy_sim2sim as sim

JOINTS = dep.T1_JOINTS
SEND_DT = 0.002        # s between LowCmds: the latest command is streamed at 500 Hz, as booster_deploy's prepare
PRIME_SECONDS = 0.5    # hold where Lindy is this long before asking for Custom mode (DDS may drop a lone first message)
PREPARE_SECONDS = 1.0  # to the prepare pose, as booster_deploy (500 steps of 2 ms)
FIRST_STATE_WAIT = 5.0
GO_SETTLE = 1.0       # s on the prepare pose before the policy starts, with --go
SDK_VERSION = "1.6.5"
parent_pid = os.getppid  # the app's (or shell's) process; when it changes, the app has closed (Linux, as on Lindy)


class SafeOutput:
    """stdout / stderr that never raise: when the app that started this program closes, its terminal goes away
    and print() would raise mid-run, before Lindy is handed back (found in lindy_rehearsal.py, 2026-12-10)."""

    def __init__(self, inner):
        self.inner = inner

    def write(self, text):
        try:
            return self.inner.write(text)
        except (OSError, ValueError):
            return len(text)

    def flush(self):
        try:
            self.inner.flush()
        except (OSError, ValueError):
            pass

    def __getattr__(self, name):
        return getattr(self.inner, name)


class Lindy:
    """The SDK side: Lindy's state in, joint targets out (streamed by a thread), modes."""

    def __init__(self, sdk, net="127.0.0.1"):
        self.sdk = sdk
        sdk.ChannelFactory.Instance().Init(0, net)
        self.client = sdk.B1LocoClient()
        self.client.Init()
        self.pub = sdk.B1LowCmdPublisher()
        self.pub.InitChannel()
        self._lock = threading.Lock()
        self._state = self._stamp = None
        self._latest = None        # (q, kp, kd) the streamer sends
        self._sending = False
        self._streamer = None
        self.sub = sdk.B1LowStateSubscriber(self._on_low)
        self.sub.InitChannel()

    # -- state --
    def _on_low(self, msg):
        motors = msg.motor_state_serial
        s = ([m.q for m in motors], [m.dq for m in motors], [m.tau_est for m in motors],
             tuple(msg.imu_state.rpy), tuple(msg.imu_state.gyro))
        with self._lock:
            self._state, self._stamp = s, time.monotonic()

    def read(self):
        """((q, dq, tau, rpy, gyro), age in s), or (None, inf) before the first message."""
        with self._lock:
            if self._state is None:
                return None, math.inf
            return self._state, time.monotonic() - self._stamp

    # -- commands --
    def _cmd(self, q, kp, kd):
        sdk = self.sdk
        motors = []
        for i in range(JOINTS):
            m = sdk.MotorCmd()
            m.q, m.dq, m.tau, m.kp, m.kd, m.weight = float(q[i]), 0.0, 0.0, float(kp[i]), float(kd[i]), 0.0
            motors.append(m)
        cmd = sdk.LowCmd()
        cmd.cmd_type = sdk.LowCmdType.SERIAL
        cmd.motor_cmd = motors  # a fresh list, assigned: the binding's getter may hand back copies
        return cmd

    def set_target(self, q, kp, kd):
        cmd = self._cmd(q, kp, kd)
        with self._lock:
            self._latest = cmd

    def start_sending(self):
        self._sending = True
        self._streamer = threading.Thread(target=self._stream, name="lowcmd_stream", daemon=True)
        self._streamer.start()

    def stop_sending(self):
        self._sending = False
        if self._streamer is not None and self._streamer is not threading.current_thread():
            self._streamer.join(timeout=1.0)

    def _stream(self):
        nxt = time.perf_counter()
        while self._sending:
            with self._lock:
                cmd = self._latest
            if cmd is not None:
                self.pub.Write(cmd)
            nxt += SEND_DT
            time.sleep(max(0.0, nxt - time.perf_counter()))

    # -- modes --
    def change_mode(self, name):
        """True if Lindy accepted the mode (the SDK raises on a refused request; old builds return a code)."""
        try:
            r = self.client.ChangeMode(getattr(self.sdk.RobotMode, "k" + name))
        except Exception as e:
            print("ChangeMode(%s) failed: %s" % (name, e), flush=True)
            return False
        if r not in (None, 0):
            print("ChangeMode(%s) refused: code %s" % (name, r), flush=True)
            return False
        return True

    def close(self):
        self.stop_sending()
        for ch in (self.sub, self.pub):
            try:
                ch.CloseChannel()
            except Exception:
                pass


def sdk_controller_class():
    """booster_deploy's BaseController, fed from the SDK. Built late: booster_deploy imports torch."""
    import torch
    from booster_deploy.controllers.base_controller import BaseController
    from booster_deploy.utils.isaaclab import math as lab_math

    class SdkController(BaseController):
        def __init__(self, cfg, lindy):
            super().__init__(cfg)
            self.lindy = lindy

        def update_state(self):
            (q, dq, tau, rpy, gyro), _ = self.lindy.read()
            d = self.robot.data
            d.joint_pos = torch.tensor(q, dtype=torch.float32)
            d.joint_vel = torch.tensor(dq, dtype=torch.float32)
            d.feedback_torque = torch.tensor(tau, dtype=torch.float32)
            d.root_pos_w = torch.zeros(3)
            d.root_quat_w = lab_math.quat_from_euler_xyz(*torch.tensor(rpy, dtype=torch.float32)).squeeze()
            d.root_lin_vel_b = torch.zeros(3)
            d.root_ang_vel_b = torch.tensor(gyro, dtype=torch.float32)

        def ctrl_step(self, dof_targets):
            self.lindy.set_target(dof_targets.tolist(), self.robot.cfg.joint_stiffness, self.robot.cfg.joint_damping)

        def run(self):
            raise NotImplementedError("Runner drives this controller")

    return SdkController


class Runner:
    """x -> Custom mode and prepare pose; r -> the policy; then hand Lindy back. Watchdog throughout."""

    def __init__(self, lindy, controller, lines, hold_only=None, go=False):
        self.lindy, self.c, self.lines, self.hold_only, self.go = lindy, controller, lines, hold_only, go
        self.stop = threading.Event()
        self.stop_reason = None
        self.armed = False
        self.errors = []  # mean |joint - motion| per policy step, rad
        self.ended_in = None
        self.parent = parent_pid()

    # -- safety --
    def _watch(self):
        while not self.stop.is_set():
            if self.armed:
                state, age = self.lindy.read()
                problem = dep.safety_problem(state[3] if state else (0.0, 0.0, 0.0), age)
                if problem is None and state is not None and len(state[0]) != JOINTS:
                    problem = "robot reports %d joints; this is for the 23-joint T1" % len(state[0])
                if problem:
                    self._safety_stop(problem)
                    return
            time.sleep(0.005)

    def _safety_stop(self, reason):
        if self.stop_reason is None:
            self.stop_reason = reason
            frame = getattr(getattr(self.c, "policy", None), "current_frame", 0) if self.c.is_running else 0
            where = " at motion frame %d (%.1f s)" % (frame, frame * self.c.cfg.policy_dt) if frame else ""
            print("SAFETY STOP%s: %s. Switching Lindy to Damping mode." % (where, reason), flush=True)
        self.stop.set()
        self.lindy.stop_sending()
        if self.lindy.change_mode("Damping"):
            self.ended_in = "Damping"

    def _wait_key(self, key, prompt):
        if self.go:  # --go: the person already said yes (the app's safety box); one second on the prepare pose
            return key == "x" or self._sleep(GO_SETTLE)
        print(prompt, flush=True)
        while not self.stop.is_set():
            line = self.lines.readline()
            if not line:
                return False  # EOF: nobody will press it
            if line.strip().lower() == key:
                return True
            if line.strip().lower() in ("q", "quit"):
                return False
        return False

    def _sleep(self, seconds):
        return not self.stop.wait(seconds)

    # -- flow --
    def run(self):
        state, _ = self.lindy.read()
        prep = self.c.robot.cfg.prepare_state
        threading.Thread(target=self._watch, name="lindy_watchdog", daemon=True).start()
        try:
            if not self._wait_key("x", "Press x (then Enter) for Custom mode: Lindy holds still, then goes to the "
                                       "prepare pose over %.0f s." % PREPARE_SECONDS):
                print("cancelled before Custom mode; Lindy was not touched", flush=True)
                return 1
            if not self._enter_custom(prep):
                return 1
            if self.hold_only is not None:
                print("holding the prepare pose for %g s" % self.hold_only, flush=True)
                self._sleep(self.hold_only)
                return self._finish()
            if not self._wait_key("r", "Press r (then Enter) to start the policy. Ctrl-C (Stop program) hands Lindy back."):
                return self._finish()
            self._play()
            return self._finish()
        except KeyboardInterrupt:
            print("\nCtrl-C: handing Lindy back", flush=True)
            return self._finish()
        except Exception as e:
            print("\nERROR: %s: %s. Handing Lindy back." % (type(e).__name__, e), flush=True)
            if self.armed:
                self._finish()
            raise

    def _enter_custom(self, prep):
        state, _ = self.lindy.read()
        q0 = list(state[0])
        self.armed = True
        self.lindy.set_target(q0, prep.stiffness, prep.damping)
        self.lindy.start_sending()
        if not self._sleep(PRIME_SECONDS):
            return False
        print("asking for Custom mode", flush=True)
        if not self.lindy.change_mode("Custom"):
            self.armed = False
            self.lindy.stop_sending()
            print("Lindy refused Custom mode; it stays in the mode it was in", flush=True)
            return False
        steps = int(round(PREPARE_SECONDS / SEND_DT))
        start = time.perf_counter()
        for i in range(1, steps + 1):
            if self.stop.is_set():
                return False
            a = i / steps
            self.lindy.set_target([x + (p - x) * a for x, p in zip(q0, prep.joint_pos)], prep.stiffness, prep.damping)
            time.sleep(max(0.0, start + i * SEND_DT - time.perf_counter()))
        print("Custom mode, prepare pose", flush=True)
        return True

    def _play(self):
        c = self.c
        real2sim = c.robot.data.real2sim_joint_indexes
        c.update_state()
        c.start()
        frames = int(c.policy.motion.time_step_total)
        nxt = time.perf_counter()
        while c.is_running and not self.stop.is_set():
            if parent_pid() != self.parent:  # nobody can press Stop any more
                print("The app that started this run closed: handing Lindy back", flush=True)
                break
            c.update_state()
            targets = c.policy_step()
            if c.policy.current_frame <= frames:
                q = c.robot.data.joint_pos[real2sim]
                self.errors.append(float((q - c.policy.cmd_dof_pos).abs().mean()))
            c.ctrl_step(targets)
            nxt += c.cfg.policy_dt
            late = time.perf_counter() - nxt
            if late > 0.5:
                self._safety_stop("policy loop %.1f s behind" % late)
                break
            time.sleep(max(0.0, nxt - time.perf_counter()))
        if self.errors:
            print("followed the motion to %.3f rad on average" % (sum(self.errors) / len(self.errors)), flush=True)

    def _finish(self):
        """Hand Lindy back: Walking, else Prepare, else Damping. Returns the exit code."""
        self.stop.set()
        self.armed = False
        if self.stop_reason is None:
            for mode in ("Walking", "Prepare", "Damping"):
                if self.lindy.change_mode(mode):
                    self.ended_in = mode
                    break
        self.lindy.stop_sending()
        if self.stop_reason:
            print("stopped: %s (Lindy is in %s mode)" % (self.stop_reason, self.ended_in or "an unknown"), flush=True)
            return 1
        if self.ended_in is None:
            print("Lindy refused Walking, Prepare and Damping: use the remote or the app's STOP now", flush=True)
            return 1
        print("done (Lindy is in %s mode)" % self.ended_in, flush=True)
        return 0 if self.ended_in == "Walking" else 1


def warm_up(controller):
    """One throw-away inference now, so Lindy never waits on torch's first call in Custom mode."""
    controller.update_state()
    controller.start()
    controller.policy_step()
    controller.stop()


def _confirm(name, seconds, hold_only, lines, go=False):
    if hold_only is not None:
        print("Test   : Custom mode and the prepare pose for %g s, no policy" % hold_only)
    else:
        print("Policy : %s" % name)
        print("Plays  : %s" % ("the first %.1f s of the motion" % seconds if seconds else "the whole motion"))
    print("Lindy's whole body will move. Lindy must be in the gantry with its feet on the ground, standing")
    print("(Prepare mode), nobody within reach, the remote or the app's STOP at hand.")
    if go:
        print("--go: no prompts; Custom mode, the prepare pose, then the policy.", flush=True)
        return
    print("Type 'yes' to continue: ", end="", flush=True)
    if lines.readline().strip().lower() != "yes":
        raise SystemExit("cancelled")


def main(argv=None, sdk=None, lines=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", nargs="?", help="folder that passed `lindy_sim2sim.py check` (default: Booster's "
                    "trained T1 dance)")
    ap.add_argument("--seconds", type=float, help="play only the first SECONDS of the motion")
    ap.add_argument("--hold-only", type=float, metavar="SECONDS",
                    help="no policy: Custom mode, prepare pose for SECONDS, then back (the first test on a new firmware)")
    # As app/robots.py: with "" the SDK wants a FASTRTPS_DEFAULT_PROFILES_FILE and creates no DDS participant.
    ap.add_argument("--go", action="store_true",
                    help="no prompts (yes, x, r): for the app, whose safety box is the yes")
    ap.add_argument("--net", default="127.0.0.1", help="address for Booster's SDK (default 127.0.0.1, as the app)")
    args = ap.parse_args(argv)
    for v in (args.seconds, args.hold_only):
        if v is not None and v <= 0:
            ap.error("--seconds and --hold-only must be positive")
    lines = lines or sys.stdin
    sys.stdout, sys.stderr = SafeOutput(sys.stdout), SafeOutput(sys.stderr)

    if sdk is None and Path(sys.prefix).resolve() != dep.ROBOT_VENV.resolve():
        py = sim.venv_python(dep.ROBOT_VENV)
        if not (py.exists() and sim.DEPLOY.exists()):
            print("Set up first, on Lindy:  python3 training/setup_env.py robot")
            return 1
        import subprocess
        return subprocess.call([str(py), str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])])
    if sdk is None:
        try:
            import booster_robotics_sdk_python as sdk
        except ImportError:
            print("Booster's SDK is not in the robot environment. Run:  python3 training/setup_env.py robot")
            return 1

    import torch
    torch.set_num_threads(1)  # leave the other cores to the SDK's threads

    policy = motion = None
    name = "Booster's trained T1 dance (booster_deploy t1_dance.pt)"
    if args.policy:
        policy, motion = dep.approved_policy(args.policy)
        name = str(policy)
    cfg = dep.make_task(policy, motion, args.seconds)
    _confirm(name, args.seconds, args.hold_only, lines, args.go)

    lindy = Lindy(sdk, args.net)
    try:
        t0 = time.monotonic()
        while lindy.read()[0] is None and time.monotonic() - t0 < FIRST_STATE_WAIT:
            time.sleep(0.05)
        state, _ = lindy.read()
        if state is None:
            print("No rt/low_state from Lindy in %.0f s: is this Lindy, and is Booster's software running?"
                  % FIRST_STATE_WAIT)
            return 1
        if len(state[0]) != JOINTS:
            print("Lindy reports %d joints; this is for the 23-joint T1" % len(state[0]))
            return 1
        controller = sdk_controller_class()(cfg, lindy)
        warm_up(controller)
        runner = Runner(lindy, controller, lines, args.hold_only, args.go)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        return runner.run()
    finally:
        lindy.close()


if __name__ == "__main__":
    sys.exit(main())

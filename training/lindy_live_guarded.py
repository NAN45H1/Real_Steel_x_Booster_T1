"""lindy_live.py with fall_guard: when Lindy starts to fall, it braces for 0.4 s (knees bent, arms in, chin
down) before going limp, instead of going limp at once.

    python training/lindy_live_guarded.py training/policies/general --sim             # rehearsal in MuJoCo
    source /opt/booster/BoosterRos2Interface/install/setup.bash                       # then on Lindy:
    python3 training/lindy_live_guarded.py training/policies/general --seconds 10

Everything else is lindy_live.py's (same policy check, prompt, calibration, safety filter, suit-loss handback to
Walking mode). lindy_live.py itself is unchanged: this is the new version to try beside it.

What changes on a fall (live_safety.problem says the trunk is 40 deg off the suit's, or the IMU says the trunk
is tilted over lindy_deploy.TILT_LIMIT):
  1. FallGuard picks front, back or side by which way the trunk tips and drives the joints to that brace pose,
     with the PD gains up to 1.8x the policy's, for about 0.4 s;
  2. then Damping mode, as before (on Lindy through Booster's mode change, as lindy_deploy's safety stop).
The watchdog keeps lindy_deploy's checks (lost state, wrong robot), and its IMU tilt stop becomes a backstop:
Damping at once if the tilt is over the limit and the brace has not started within BRACE_START_TIMEOUT.

NOT RUN ON LINDY YET. First runs: on the gantry, with the gantry catching Lindy before it lands, to see the
brace move once. A real fall onto the floor only once Mike decides the hands can take it.
Get up afterwards: Booster's firmware has its own get-up (B1LocoClient.GetUp, the app's "Get up" button).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import lindy_deploy as deploy
import lindy_live as live
import lindy_sim2sim as sim

BRACE_START_TIMEOUT = 0.1   # s the watchdog waits for the brace to start once the IMU tilt is over the limit
SIM_LIMP_SECONDS = 2.0      # --sim: lie limp this long after the brace, then close
FELL = "falling: braced, then Damping"


def guarded_policy_class(base, port, actor, calibration, seconds, torque_fraction):
    import numpy as np
    import torch
    import fall_guard
    import live_safety
    import live_suit

    Live = live.live_policy_class(base, port, actor, calibration, seconds, torque_fraction)
    lo, hi = (np.array(b, float) for b in deploy.limit_bounds())

    class GuardedFollowPolicy(Live):
        __module__ = base.__module__

        def __init__(self, cfg, controller):
            super().__init__(cfg, controller)
            r = self.robot
            self.kp0, self.kd0 = r.joint_stiffness.clone(), r.joint_damping.clone()
            self.guard = fall_guard.FallGuard(r.default_joint_pos.cpu().numpy(), lo, hi, controller.cfg.policy_dt)
            self.portal = getattr(controller, "portal", None)   # None in --sim
            self.phase = "follow"                               # -> "brace" -> "limp"
            self.limp_steps = 0

        def _falling(self):
            quat = self.robot.data.root_quat_w.cpu().numpy()
            why = live_safety.problem(quat, 0.0, self.cmd_root_quat_w.cpu().numpy())
            roll, pitch = live_safety.tilt(quat)
            if why is None and max(abs(roll), abs(pitch)) > deploy.TILT_LIMIT:
                why = "trunk tilted %.0f deg" % np.degrees(max(abs(roll), abs(pitch)))
            return why

        def _set_gains(self, gain):
            self.robot.joint_stiffness.copy_(self.kp0 * gain)
            self.robot.joint_damping.copy_(self.kd0 * gain)

        def _brace_step(self):
            step = self.guard()
            if step is not None:
                goal, gain = step
                self._set_gains(gain)
                self.last_targets = torch.tensor(goal, dtype=torch.float32, device=self.cfg.device)
                return self.last_targets
            if self.phase == "brace":
                self.phase = "limp"
                print("Brace done: Damping.")
                if self.portal is not None:
                    self.portal.fell.set()        # the watchdog switches Lindy to Damping mode
            # --sim: Damping by hand (no stiffness, the policy's damping), then close
            self.robot.joint_stiffness.zero_()
            self.robot.joint_damping.copy_(self.kd0)
            self.limp_steps += 1
            if self.portal is None and self.limp_steps * self.controller.cfg.policy_dt >= SIM_LIMP_SECONDS:
                self.controller.stop()
            return self.robot.data.joint_pos.clone()

        def inference(self):
            if self.phase != "follow":
                return self._brace_step()
            try:
                raw = base.inference(self)                    # BeyondMimic's step, without lindy_live's stops
                q = self.robot.data.joint_pos.cpu().numpy()
                dq = self.robot.data.joint_vel.cpu().numpy()
                targets = torch.tensor(self.safe(raw.cpu().numpy(), q, dq), dtype=raw.dtype, device=raw.device)
            except live_suit.StreamLost as e:
                self.stream_lost = str(e)
                print("\nSuit stream lost (%s): handing Lindy back." % e)
                self.controller.stop()
                return self.last_targets
            why = self._falling()
            if why:
                self.phase = "brace"
                self.guard.start(self.robot.data.joint_pos.cpu().numpy(), self.robot.data.root_quat_w.cpu().numpy())
                if self.portal is not None:
                    self.portal.bracing.set()
                print("\nFalling (%s): bracing to the %s." % (why, self.guard.direction))
                return self._brace_step()
            self.last_targets = targets
            if self.end_frame is not None and self.current_frame >= self.end_frame:
                self.controller.stop()
            return targets

    return GuardedFollowPolicy


def guarded_portal_class(base):
    """lindy_deploy's portal; the IMU tilt stop waits BRACE_START_TIMEOUT for the brace, and the brace's end
    switches Lindy to Damping."""
    import multiprocessing as mp

    Portal = deploy.lindy_portal_class(base)

    class GuardedPortal(Portal):
        def __init__(self, cfg):
            self.bracing, self.fell = mp.Event(), mp.Event()   # shared with the policy's process
            self._tilted_since = None
            super().__init__(cfg)

        def _watch(self):
            while not self.exit_event.is_set():
                if self.inference_process is not None:
                    if self.fell.is_set():
                        self._safety_stop(FELL)
                    problem = deploy.safety_problem((0.0, 0.0, 0.0), time.monotonic() - self._stamp)
                    tilt = deploy.safety_problem(self._rpy, 0.0)
                    if tilt and not self.bracing.is_set():
                        self._tilted_since = self._tilted_since or time.monotonic()
                        if time.monotonic() - self._tilted_since > BRACE_START_TIMEOUT:
                            problem = problem or tilt + " and the brace did not start"
                    else:
                        self._tilted_since = None
                    if problem:
                        self._safety_stop(problem)
                time.sleep(0.005)

    return GuardedPortal


def make_task(policy, port, actor, calibration, seconds, torque_fraction):
    """lindy_live.make_task, with the guarded policy."""
    cfg = sim.load_task(ghost=False)
    cfg.policy.checkpoint_path = str(Path(policy).resolve())
    cfg.policy.stop_at_motion_end = False
    cfg.policy.constructor = guarded_policy_class(cfg.policy.constructor, port, actor, calibration, seconds,
                                                  torque_fraction)
    return cfg


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", help="general policy folder that passed `lindy_follow.py`")
    ap.add_argument("--sim", action="store_true", help="MuJoCo on this PC instead of the robot")
    ap.add_argument("--seconds", type=float, help="hand back after SECONDS (use it for the first runs)")
    ap.add_argument("--port", type=int, default=14043, help="Rokoko Studio Custom stream port")
    ap.add_argument("--actor", help="Rokoko actor name (default: the first with every bone)")
    args = ap.parse_args(raw)
    if args.seconds is not None and args.seconds <= 0:
        ap.error("--seconds must be positive")

    venv = sim.SIM_VENV if args.sim else deploy.ROBOT_VENV
    if Path(sys.prefix).resolve() != venv.resolve():
        py = sim.venv_python(venv)
        if not (py.exists() and sim.DEPLOY.exists()):
            print("Set up first:  python training/setup_env.py %s" % ("sim" if args.sim else "robot"))
            return 1
        return subprocess.call([str(py), str(Path(__file__).resolve()), *raw])
    if not args.sim:
        try:
            import rclpy  # noqa: F401
            import booster_interface  # noqa: F401
        except ImportError:
            print("Booster's ROS 2 interface is not loaded. Run this first:\n  source %s" % deploy.ROS_SETUP)
            return 1

    import live_safety
    policy = live.approved_policy(args.policy)
    live._confirm(policy, args.seconds, on_robot=not args.sim)
    calibration = live.calibrate(args.port, args.actor)
    cfg = make_task(policy, args.port, args.actor, calibration, args.seconds, live_safety.TORQUE_FRACTION)

    if args.sim:
        from booster_deploy.controllers.mujoco_controller import MujocoController
        cfg.mujoco.visualize_reference_ghost = True
        print("Solid robot = physics with the policy; see-through robot = your retargeted pose. Close the window to stop.")
        MujocoController(cfg).run()
        return 0

    from booster_deploy.controllers.booster_robot_controller import BoosterRobotPortal
    with guarded_portal_class(BoosterRobotPortal)(cfg) as portal:
        portal.run()
    if portal.stop_reason:
        print("stopped: %s (Lindy is in Damping mode)" % portal.stop_reason)
        return 1
    print("done (Lindy is back in Walking mode)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

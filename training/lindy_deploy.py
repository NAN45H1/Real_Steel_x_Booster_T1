"""Run a whole-body policy on Lindy (the real T1) through Booster's booster_deploy. Runs ON the robot.

    source /opt/booster/BoosterRos2Interface/install/setup.bash
    python3 training/lindy_deploy.py --seconds 5                          # Booster's trained T1 dance, first 5 s
    python3 training/lindy_deploy.py training/policies/t1_dance --seconds 5   # a policy we trained
    python3 training/lindy_deploy.py training/policies/t1_dance              # the whole motion

Order: pass `lindy_sim2sim.py check` on the laptop, watch it, then run it here with Lindy on the gantry
and the remote in hand. A policy folder that has no passing check.json (written by `check`), or whose
files changed since the check, is refused.

What happens (booster_deploy's own flow):
  1. Safety prompt: type yes.
  2. X on the remote (or x on the keyboard): Custom mode; Lindy moves to the prepare pose over 1 s.
  3. A on the remote (or r): the policy plays the motion, then holds the last frame for HOLD_SECONDS.
  4. At the end, or on Ctrl-C: Booster's Walking mode takes over again.

Safety on top of booster_deploy's own (it stops when the trunk is more than 60 deg off the motion):
  - every joint target stays LIMIT_MARGIN inside the T1_23dof.urdf joint limits;
  - IMU roll or pitch over TILT_LIMIT, robot state missing for STATE_TIMEOUT, or a robot that is not the
    23-joint T1: stop at once and switch to Damping mode (limp; Lindy hangs in the gantry);
  - --seconds plays only the start of the motion, for the first runs.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import lindy_sim2sim as sim

ROBOT_VENV = sim.EXTERNAL / "robot-venv"
ROS_SETUP = "/opt/booster/BoosterRos2Interface/install/setup.bash"
T1_JOINTS = 23
TILT_LIMIT = 0.6     # rad of IMU roll or pitch, as t1_arm_follow. GUESS: Booster's dance stays under 0.21 rad in MuJoCo
STATE_TIMEOUT = 0.5  # s without /low_state, as t1_arm_follow
LIMIT_MARGIN = 0.05  # rad inside each joint limit, as t1_arm_follow
HOLD_SECONDS = 2.0   # keep tracking the last frame this long before handing back, as `lindy_sim2sim.py check`

# (lower, upper) rad from booster_assets 12a9751 robots/T1/T1_23dof.urdf, in booster_deploy's real joint order
# (head yaw, head pitch, left arm x4, right arm x4, waist, left leg x6, right leg x6).
T1_LIMITS = [
    (-1.309, 1.309), (-0.35, 0.96),
    (-3.276, 1.196), (-1.623, 1.736), (-2.235, 2.235), (-2.077, 1.658),
    (-3.276, 1.196), (-1.736, 1.623), (-2.235, 2.235), (-1.658, 2.077),
    (-1.012, 1.012),
    (-2.967, 2.191), (-0.363, 1.536), (-1.076, 1.062), (0.0, 2.145), (-0.87, 0.35), (-0.44, 0.44),
    (-2.967, 2.191), (-1.536, 0.363), (-1.076, 1.062), (0.0, 2.145), (-0.87, 0.35), (-0.44, 0.44),
]


# -- checks that need no robot --------------------------------------------------------------------

def approved_policy(folder):
    """(policy file, motion.npz) of a folder that passed `lindy_sim2sim.py check` unchanged; else SystemExit."""
    policy, motion = sim.find_policy(folder)
    record_file = Path(folder) / "check.json"
    if not record_file.is_file():
        raise SystemExit("%s has not been checked. On the laptop run:  python training/lindy_sim2sim.py check %s"
                         % (folder, folder))
    record = json.loads(record_file.read_text())
    if not record["passed"]:
        raise SystemExit("%s failed `lindy_sim2sim.py check`; it does not go on Lindy." % folder)
    if record["policy_file"] != policy.name or record["policy_sha256"] != sim.sha256(policy) \
            or record["motion_sha256"] != sim.sha256(motion):
        raise SystemExit("%s changed since it was checked. Run `lindy_sim2sim.py check %s` again." % (folder, folder))
    return policy, motion


def safety_problem(rpy, state_age):
    """None if Lindy may keep running the policy, else why not."""
    if state_age > STATE_TIMEOUT:
        return "lost robot state for %.2f s" % state_age
    if abs(rpy[0]) > TILT_LIMIT or abs(rpy[1]) > TILT_LIMIT:
        return "robot is tilting (roll %.2f, pitch %.2f rad)" % (rpy[0], rpy[1])
    return None


def limit_bounds():
    lo = [a + LIMIT_MARGIN for a, _ in T1_LIMITS]
    hi = [b - LIMIT_MARGIN for _, b in T1_LIMITS]
    return lo, hi


# -- booster_deploy, extended ---------------------------------------------------------------------

def lindy_policy_class(base):
    """booster_deploy's BeyondMimic policy, with joint targets kept inside the limits and a clean end."""
    import torch

    lo, hi = (torch.tensor(b, dtype=torch.float32) for b in limit_bounds())

    class LindyPolicy(base):
        # booster_deploy resolves checkpoint and motion paths next to the policy class's module file.
        __module__ = base.__module__

        def reset(self):
            super().reset()
            self.end_frame = self.motion.time_step_total + int(round(HOLD_SECONDS / self.controller.cfg.policy_dt))

        def inference(self):
            targets = super().inference()
            if self.current_frame >= self.end_frame:
                self.controller.stop()
            return torch.clamp(targets, lo.to(targets.device), hi.to(targets.device))

    return LindyPolicy


def lindy_portal_class(base):
    """booster_deploy's robot portal, plus a watchdog: tilt, lost state, wrong robot -> Damping mode at once."""

    class LindyPortal(base):
        def __init__(self, cfg):
            # The /low_state callback starts inside base.__init__, so these must exist first.
            self.stop_reason = None
            self._rpy = (0.0, 0.0, 0.0)
            self._stamp = None
            super().__init__(cfg)
            threading.Thread(target=self._watch, name="lindy_watchdog", daemon=True).start()

        def _low_state_handler(self, msg):
            if len(msg.motor_state_serial) != T1_JOINTS:
                self._safety_stop("robot reports %d joints; this is for the 23-joint T1" % len(msg.motor_state_serial))
                return
            self._rpy, self._stamp = tuple(msg.imu_state.rpy), time.monotonic()
            super()._low_state_handler(msg)

        def _watch(self):
            while not self.exit_event.is_set():
                if self.inference_process is not None:  # armed once a policy publishes joint targets
                    problem = safety_problem(self._rpy, time.monotonic() - self._stamp)
                    if problem:
                        self._safety_stop(problem)
                time.sleep(0.005)

        def _safety_stop(self, reason):
            if self.stop_reason is None:
                self.stop_reason = reason
                self.logger.error("SAFETY STOP: %s. Switching Lindy to Damping mode.", reason)
            self._safety_abort = True  # booster_deploy then exits to Damping instead of Walking
            self.exit_event.set()

    return LindyPortal


def make_task(policy, motion, seconds):
    cfg = sim.load_task(policy, motion, ghost=False)
    if seconds is not None:
        cfg.policy.motion_frame_range = (0, max(1, int(round(seconds / cfg.policy_dt))))
    cfg.policy.stop_at_motion_end = False  # LindyPolicy ends it after holding the last frame
    cfg.policy.constructor = lindy_policy_class(cfg.policy.constructor)
    return cfg


# -- command line ---------------------------------------------------------------------------------

def _confirm(name, seconds):
    print("Policy : %s" % name)
    print("Plays  : %s" % ("the first %.1f s of the motion" % seconds if seconds else "the whole motion"))
    print("Lindy's whole body will move. Lindy must be in the gantry with its feet on the ground, standing")
    print("(Prepare mode), Booster firmware 1.7.2 or newer (older: lindy_sdk_deploy.py), remote in hand, nobody within reach.")
    print("Type 'yes' to continue: ", end="", flush=True)
    if input().strip().lower() != "yes":
        raise SystemExit("cancelled")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", nargs="?", help="folder from `lindy_train.py export` that passed `lindy_sim2sim.py "
                    "check` (default: Booster's trained T1 dance)")
    ap.add_argument("--seconds", type=float, help="play only the first SECONDS of the motion")
    args = ap.parse_args(argv)
    if args.seconds is not None and args.seconds <= 0:
        ap.error("--seconds must be positive")

    if Path(sys.prefix).resolve() != ROBOT_VENV.resolve():
        py = sim.venv_python(ROBOT_VENV)
        if not (py.exists() and sim.DEPLOY.exists()):
            print("Set up first, on Lindy:  python3 training/setup_env.py robot")
            return 1
        return subprocess.call([str(py), str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])])

    try:
        import rclpy  # noqa: F401
        import booster_interface  # noqa: F401
    except ImportError:
        print("Booster's ROS 2 interface is not loaded. Run this first:\n  source %s" % ROS_SETUP)
        return 1

    policy = motion = None
    name = "Booster's trained T1 dance (booster_deploy t1_dance.pt)"
    if args.policy:
        policy, motion = approved_policy(args.policy)
        name = str(policy)
    cfg = make_task(policy, motion, args.seconds)
    _confirm(name, args.seconds)

    from booster_deploy.controllers.booster_robot_controller import BoosterRobotPortal
    with lindy_portal_class(BoosterRobotPortal)(cfg) as portal:
        portal.run()
    if portal.stop_reason:
        print("stopped: %s (Lindy is in Damping mode)" % portal.stop_reason)
        return 1
    print("done (booster_deploy asked for Walking mode; if it logged that the switch failed, check Lindy's mode)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

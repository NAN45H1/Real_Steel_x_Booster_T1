"""Lindy follows your Rokoko suit live, with a general policy, through Booster's booster_deploy.

    python training/lindy_live.py training/policies/general --sim                # rehearsal: MuJoCo window, laptop
    source /opt/booster/BoosterRos2Interface/install/setup.bash                  # then on Lindy:
    python3 training/lindy_live.py training/policies/general --seconds 10        # first runs: 10 s at most
    python3 training/lindy_live.py training/policies/general

The policy must have passed `lindy_follow.py motion|take` unchanged (follow_check.json). Rokoko Studio's
Custom stream (JSON, port 14043) must be sent to the machine this runs on: in Studio, set the stream's IP
to Lindy's address for the robot, or this laptop's for --sim.

What happens:
  1. Safety prompt: type yes.
  2. Calibration: stand still and straight, feet flat, for 1 s (live_suit.py).
  3. --sim: Lindy follows you in a MuJoCo window.
     On Lindy (booster_deploy's flow): X on the remote (or x): Custom mode, Lindy moves to the prepare pose.
     Stand the way you calibrated, then A (or r): Lindy follows you.
  4. Ctrl-C, --seconds reached, or the suit stream lost for 0.25 s: Booster's Walking mode takes over.

Safety: live_safety.py's filter on every joint target (the joint limits and a 40 rad/s speed limit against
suit glitches; the policy trained with exactly these; --torque < 1 adds an experimental torque cap);
a stop when the trunk is 0.7 rad off where the suit wants it (falling): Damping on Lindy; plus everything
lindy_deploy.py does (joint targets inside the limits, tilt / lost robot state / wrong
robot -> Damping mode at once, booster_deploy's stop when the trunk is >60 deg off the target), plus the
stream-loss handback. Lindy on the gantry, remote in hand, nobody within reach.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import lindy_deploy as deploy
import lindy_sim2sim as sim

CHECK_FILE = "follow_check.json"


def approved_policy(folder):
    """policy.pt of a folder that passed `lindy_follow.py` unchanged; else SystemExit."""
    policy = Path(folder) / "policy.pt"
    record_file = Path(folder) / CHECK_FILE
    if not policy.is_file():
        raise SystemExit("no policy.pt in %s" % folder)
    if not record_file.is_file():
        raise SystemExit("%s has not been checked live. On the laptop run:  python training/lindy_follow.py "
                         "motion %s <a motion it never trained on>" % (folder, folder))
    record = json.loads(record_file.read_text())
    if not record["passed"]:
        raise SystemExit("%s failed `lindy_follow.py`; it does not go on Lindy." % folder)
    if record["policy_sha256"] != hashlib.sha256(policy.read_bytes()).hexdigest():
        raise SystemExit("%s changed since it was checked. Run `lindy_follow.py` on it again." % folder)
    return policy


def live_policy_class(base, port, actor, calibration, seconds, torque_fraction):
    """booster_deploy's BeyondMimic policy with the target taken from the suit, live, instead of a motion file."""
    import numpy as np
    import torch
    from booster_deploy.controllers.base_controller import Policy
    from booster_deploy.utils.isaaclab import math as lab_math
    from booster_deploy.utils.policy_runner import create_policy_runner
    import live_suit
    import live_safety

    lo, hi = deploy.limit_bounds()

    class LiveFollowPolicy(base):
        # booster_deploy resolves paths next to the policy class's module file.
        __module__ = base.__module__

        def __init__(self, cfg, controller):
            Policy.__init__(self, cfg, controller)  # BeyondMimicPolicy.__init__ would load a motion file
            self.cfg = cfg
            device = torch.device(cfg.device)
            self._model = create_policy_runner(cfg.checkpoint_path, device)
            self.robot = controller.robot
            factors = torch.tensor(cfg.action_scale_factors, dtype=torch.float32)
            self.action_scale = (factors * self.robot.effort_limit / self.robot.joint_stiffness).to(device)
            self.robot.data.to(cfg.device)
            self.default_joint_pos = self.robot.default_joint_pos.to(cfg.device)
            self.suit = live_suit.SuitStream(port, actor)
            self.retarget = live_suit.LiveRetargeter(calibration)
            self.target = live_suit.LiveTarget(self.robot.data.real2sim_joint_indexes, controller.cfg.policy_dt)
            self.end_frame = None if seconds is None else int(round(seconds / controller.cfg.policy_dt))
            self.stream_lost = None
            r = self.robot
            self.safe = live_safety.SafetyFilter(lo, hi, np.asarray(r.joint_stiffness, float),
                                                 np.asarray(r.effort_limit, float), controller.cfg.policy_dt,
                                                 kd=np.asarray(r.joint_damping, float), torque_fraction=torque_fraction)

        def reset(self):
            self.init_root_yaw_quat_w_inv = lab_math.quat_inv(lab_math.yaw_quat_zxy(self.robot.data.root_quat_w))
            self.current_frame = 0
            self.last_action = torch.zeros(self.robot.num_joints, dtype=torch.float32, device=self.cfg.device)
            self.last_targets = self.robot.data.joint_pos.clone()
            self.safe.start(self.robot.data.joint_pos.cpu().numpy())
            self._update(self.suit.wait())

        def _update(self, bones):
            qpos = self.retarget(bones)
            joints, speed, trunk = self.target(qpos)
            f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=self.cfg.device)  # noqa: E731
            self.cmd_dof_pos, self.cmd_dof_vel = f(joints), f(speed)
            self.cmd_root_pos_w, self.cmd_root_quat_w = f(qpos[:3]), f(trunk)

        def _set_command(self):
            bones = self.suit.poll()
            if bones is not None:  # no new suit frame this step: keep the last target as it was
                self._update(bones)

        def inference(self):
            try:
                raw = super().inference()
                q = self.robot.data.joint_pos.cpu().numpy()
                dq = self.robot.data.joint_vel.cpu().numpy()
                targets = torch.tensor(self.safe(raw.cpu().numpy(), q, dq), dtype=raw.dtype, device=raw.device)
                why = live_safety.problem(self.robot.data.root_quat_w.cpu().numpy(), 0.0,
                                          self.cmd_root_quat_w.cpu().numpy())
                if why:   # falling, or tilted past TILT_LIMIT (on Lindy the portal checks the IMU for that too)
                    print("\nSafety stop: %s." % why)
                    stop = getattr(self.controller, "_safety_stop", None)   # on Lindy: Damping mode
                    stop(why) if stop else self.controller.stop()
                    return self.last_targets
            except live_suit.StreamLost as e:
                self.stream_lost = str(e)
                print("\nSuit stream lost (%s): handing Lindy back." % e)
                self.controller.stop()
                return self.last_targets
            self.last_targets = targets
            if self.end_frame is not None and self.current_frame >= self.end_frame:
                self.controller.stop()
            return targets

    return LiveFollowPolicy


def make_task(policy, port, actor, calibration, seconds, torque_fraction=None):
    if torque_fraction is None:
        import live_safety
        torque_fraction = live_safety.TORQUE_FRACTION
    cfg = sim.load_task(ghost=False)  # Booster's T1 BeyondMimic config: robot, gains, action scale
    cfg.policy.checkpoint_path = str(Path(policy).resolve())
    cfg.policy.stop_at_motion_end = False
    cfg.policy.constructor = live_policy_class(cfg.policy.constructor, port, actor, calibration, seconds,
                                              torque_fraction)
    return cfg


def calibrate(port, actor):
    import live_suit
    print("Calibration: stand still and straight, feet flat, facing where Lindy faces. Press Enter when ready: ",
          end="", flush=True)
    input()
    stream = live_suit.SuitStream(port, actor)
    try:
        calibration = stream.calibrate()
    finally:
        stream.close()
    print("Calibrated (%d suit frames)." % len(next(iter(calibration.values()))))
    return calibration


def _confirm(name, seconds, on_robot):
    print("Policy : %s" % name)
    print("Runs   : %s" % ("at most %.1f s" % seconds if seconds else "until Ctrl-C"))
    if on_robot:
        print("Lindy's whole body will follow you. Lindy must be in the gantry with its feet on the ground,")
        print("standing (Prepare mode), Booster firmware 1.7.2 or newer, remote in hand, nobody within reach.")
    print("Type 'yes' to continue: ", end="", flush=True)
    if input().strip().lower() != "yes":
        raise SystemExit("cancelled")


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", help="general policy folder that passed `lindy_follow.py`")
    ap.add_argument("--sim", action="store_true", help="MuJoCo on this PC instead of the robot")
    ap.add_argument("--seconds", type=float, help="hand back after SECONDS (use it for the first runs)")
    ap.add_argument("--port", type=int, default=14043, help="Rokoko Studio Custom stream port")
    ap.add_argument("--actor", help="Rokoko actor name (default: the first with every bone)")
    ap.add_argument("--torque", type=float, default=None,
                    help="cap motor torque at this fraction of its limit (experimental: 1.0 = no cap, the default)")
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

    policy = approved_policy(args.policy)
    _confirm(policy, args.seconds, on_robot=not args.sim)
    calibration = calibrate(args.port, args.actor)
    import live_safety
    torque = live_safety.TORQUE_FRACTION if args.torque is None else args.torque
    if not 0.2 <= torque <= 1.0:
        ap.error("--torque must be between 0.2 and 1.0")
    cfg = make_task(policy, args.port, args.actor, calibration, args.seconds, torque)

    if args.sim:
        from booster_deploy.controllers.mujoco_controller import MujocoController
        cfg.mujoco.visualize_reference_ghost = True
        print("Solid robot = physics with the policy; see-through robot = your retargeted pose. Close the window to stop.")
        MujocoController(cfg).run()
        return 0

    from booster_deploy.controllers.booster_robot_controller import BoosterRobotPortal
    with deploy.lindy_portal_class(BoosterRobotPortal)(cfg) as portal:
        portal.run()
    if portal.stop_reason:
        print("stopped: %s (Lindy is in Damping mode)" % portal.stop_reason)
        return 1
    print("done (Lindy is back in Walking mode)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

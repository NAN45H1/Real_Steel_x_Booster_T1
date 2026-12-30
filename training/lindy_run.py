"""Play a policy we trained on Lindy with our own code: Booster's motor SDK underneath, nothing else of Booster's.

    python3 training/lindy_run.py training/policies/boxing_t1 --seconds 5        # asks yes, x, r
    python3 training/lindy_run.py training/policies/boxing_t1 --seconds 5 --go   # no prompts

Same flow, safety and SDK side as lindy_sdk_deploy.py (whose Lindy and Runner it reuses: Custom mode, prepare pose,
policy, back to Walking; tilt / lost state / wrong robot -> Damping; joint targets inside the limits; only policies
that passed `lindy_sim2sim.py check`). The difference is the policy step: here it is ours (MimicPolicy below), not
booster_deploy's. It computes the same observation our training uses (BeyondMimic: motion command, anchor
orientation, angular velocity, joint positions / velocities, last action) and the same action scaling, so every
policy we train plays unchanged. lindy_sdk_deploy.py and the app are not changed by this file.
"""
import argparse
import signal
import sys
import time
from pathlib import Path

import numpy as np

import lindy_deploy as dep
import lindy_sdk_deploy as sdkdep

# -- the T1, as booster_deploy's T1_23DOF_CFG and our training (real joint order unless "sim") -------------------

JOINTS = ["aahead_yaw_joint", "aahead_pitch_joint",
          "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_pitch_joint", "left_elbow_yaw_joint",
          "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_pitch_joint", "right_elbow_yaw_joint",
          "waist_yaw_joint",
          "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
          "left_knee_pitch_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
          "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
          "right_knee_pitch_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint"]
SIM_JOINTS = ["aahead_yaw_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "waist_yaw_joint",
              "aahead_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_hip_pitch_joint",
              "right_hip_pitch_joint", "left_elbow_pitch_joint", "right_elbow_pitch_joint", "left_hip_roll_joint",
              "right_hip_roll_joint", "left_elbow_yaw_joint", "right_elbow_yaw_joint", "left_hip_yaw_joint",
              "right_hip_yaw_joint", "left_knee_pitch_joint", "right_knee_pitch_joint", "left_ankle_pitch_joint",
              "right_ankle_pitch_joint", "left_ankle_roll_joint", "right_ankle_roll_joint"]
REAL2SIM = [JOINTS.index(n) for n in SIM_JOINTS]
SIM2REAL = [SIM_JOINTS.index(n) for n in JOINTS]
_LEG = [33.09289409642191, 30.200989467333436, 30.200989467333436, 40.17399573981213, 42.89592209406327,
        12.868776628218983]
STIFFNESS = [1.1369784270054941] * 2 + [17.846013390278234] * 8 + [30.200989467333436] + _LEG + _LEG
_LEG_D = [3.950173257496611, 3.6049775699942876, 3.6049775699942876, 4.795417504307883, 5.120323529816263 / 2,
          1.5360970589448788 / 0.6]
DAMPING = [0.13571680263507907] * 2 + [2.130210934160201] * 8 + [3.6049775699942876] + _LEG_D + _LEG_D
DEFAULT_POS = [0, 0, 0.2, -1.3, 0, -0.5, 0.2, 1.3, 0, 0.5, 0, -0.2, 0, 0, 0.4, -0.2, 0, -0.2, 0, 0, 0.4, -0.2, 0]
EFFORT = [7.0, 7.0] + [38.3] * 8 + [68] + [98.8, 68, 68, 130.5, 73.1, 17.2] * 2
# booster_deploy's T1 BeyondMimic task (the one our policies train against), real joint order
ACTION_FACTORS = [0.25, 0.25, 0.5, 0.5, 0.5, 0.7, 0.5, 0.5, 0.5, 0.7, 0.16, 0.35, 0.35, 0.28, 0.3, 0.17, 0.28,
                  0.35, 0.35, 0.28, 0.3, 0.17, 0.28]
POLICY_DT = 0.02
ANCHOR = "trunk"


class Prepare:
    """The prepare pose and gains booster_deploy stands the T1 in before a policy (real order)."""
    stiffness = [40., 40., 40., 50., 20., 20, 40., 50., 20., 20, 350.,
                 350., 350., 180., 350., 350., 350., 350., 350., 180., 350., 350., 350.]
    damping = [0.65, 0.65, 0.5, 1.5, 0.2, 0.2, 0.5, 1.5, 0.2, 0.2, 5.,
               7.5, 7.5, 3., 5.5, 5.0, 5.0, 7.5, 7.5, 3., 5.5, 5.0, 5.0]
    joint_pos = [0, 0, 0.0, -1.4, 0, -0., 0.0, 1.4, 0, 0., 0.,
                 -0.1, 0.0, 0.0, 0.2, -0.1, 0.0, -0.1, 0.0, 0.0, 0.2, -0.1, 0.0]


# -- quaternions (w, x, y, z), torch ---------------------------------------------------------------------------

def _t():
    import torch
    return torch


def quat_mul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return _t().stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                       w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def quat_inv(q):
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0]) / (q * q).sum(-1, keepdim=True)


def yaw_quat(q):
    """The yaw part of q, extracted as booster_deploy's yaw_quat_zxy (yaw = atan2(-R01, R11))."""
    w, x, y, z = q.unbind(-1)
    yaw = _t().atan2(-2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z))
    zero = _t().zeros_like(yaw)
    return _t().stack([_t().cos(0.5 * yaw), zero, zero, _t().sin(0.5 * yaw)], -1)


def quat_from_rpy(roll, pitch, yaw):
    torch = _t()
    cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    return torch.stack([cy * cr * cp + sy * sr * sp, cy * sr * cp - sy * cr * sp,
                        cy * cr * sp + sy * sr * cp, sy * cr * cp - cy * sr * sp], -1)


def matrix_first_two_columns(q):
    w, x, y, z = q.unbind(-1)
    s = 2.0 / (q * q).sum(-1)
    return _t().stack([1 - s * (y * y + z * z), s * (x * y - z * w),
                       s * (x * y + z * w), 1 - s * (x * x + z * z),
                       s * (x * z - y * w), s * (y * z + x * w)], -1)


# -- the motion and the policy -----------------------------------------------------------------------------------

class Motion:
    """motion.npz from `lindy_train.py export`: joints in the policy's order, the trunk's orientation relative to
    the first frame's heading (booster_deploy's align_to_first_frame; the policy does not see positions)."""

    def __init__(self, path, frames=None):
        torch = _t()
        d = np.load(path)
        end = int(d["joint_pos"].shape[0]) if frames is None else min(frames, int(d["joint_pos"].shape[0]))
        joints = [str(n) for n in d["joint_names"]]
        cols = [joints.index(n) for n in SIM_JOINTS]
        anchor = [str(n) for n in d["body_names"]].index(ANCHOR)
        self.joint_pos = torch.tensor(d["joint_pos"][:end][:, cols], dtype=torch.float32)
        self.joint_vel = torch.tensor(d["joint_vel"][:end][:, cols], dtype=torch.float32)
        quat = torch.tensor(d["body_quat_w"][:end, anchor], dtype=torch.float32)
        self.anchor_quat = quat_mul(quat_inv(yaw_quat(quat[:1])).expand_as(quat), quat)
        self.frames = self.joint_pos.shape[0]


def load_model(path):
    torch = _t()
    if Path(path).suffix.lower() == ".onnx":
        import onnxruntime as ort
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        return lambda obs: torch.from_numpy(np.asarray(session.run(None, {name: obs.numpy()})[0], dtype=np.float32))
    model = torch.jit.load(str(path), map_location="cpu").eval()
    return lambda obs: model(obs)


class MimicPolicy:
    """Our BeyondMimic step: Lindy's state in, joint targets out (real order, inside the joint limits).
    After the motion it keeps tracking the last frame for HOLD_SECONDS, then says it is done."""

    def __init__(self, policy_file, motion_file, seconds=None):
        torch = _t()
        self.model = load_model(policy_file)
        self.motion = Motion(motion_file, None if seconds is None else max(1, int(round(seconds / POLICY_DT))))
        f = torch.tensor(ACTION_FACTORS)
        self.action_scale = f * torch.tensor(EFFORT) / torch.tensor(STIFFNESS)
        self.default = torch.tensor(DEFAULT_POS, dtype=torch.float32)
        lo, hi = dep.limit_bounds()
        self.lo, self.hi = torch.tensor(lo), torch.tensor(hi)
        self.end_frame = self.motion.frames + int(round(dep.HOLD_SECONDS / POLICY_DT))

    def reset(self, rpy):
        torch = _t()
        self.yaw0_inv = quat_inv(yaw_quat(quat_from_rpy(*torch.tensor(rpy, dtype=torch.float32))))
        self.frame = 0
        self.last_action = torch.zeros(len(JOINTS))

    @property
    def done(self):
        return self.frame >= self.end_frame

    def observation(self, q, dq, rpy, gyro):
        torch = _t()
        i = min(self.frame, self.motion.frames - 1)
        self.cmd_pos = self.motion.joint_pos[i]
        cur = quat_mul(self.yaw0_inv, quat_from_rpy(*torch.tensor(rpy, dtype=torch.float32)))
        ori = quat_mul(quat_inv(cur), self.motion.anchor_quat[i])  # the motion's trunk, seen from Lindy's
        q, dq = torch.tensor(q, dtype=torch.float32), torch.tensor(dq, dtype=torch.float32)
        return torch.cat([self.cmd_pos, self.motion.joint_vel[i], matrix_first_two_columns(ori),
                          torch.tensor(gyro, dtype=torch.float32), (q - self.default)[REAL2SIM], dq[REAL2SIM],
                          self.last_action]).reshape(1, -1)

    def step(self, q, dq, rpy, gyro):
        torch = _t()
        with torch.no_grad():
            action = self.model(self.observation(q, dq, rpy, gyro)).flatten()
        self.frame += 1
        self.last_action = action
        targets = action[SIM2REAL] * self.action_scale + self.default
        return torch.clamp(targets, self.lo, self.hi)


# -- what lindy_sdk_deploy's Runner drives -----------------------------------------------------------------------

class _Data:
    real2sim_joint_indexes = REAL2SIM


class Controller:
    """MimicPolicy fed from the SDK, with the few names lindy_sdk_deploy's Runner uses."""

    def __init__(self, policy, lindy):
        self.policy, self.lindy = policy, lindy
        self.policy.current_frame = 0
        self.robot = type("Robot", (), {"cfg": type("Cfg", (), {"prepare_state": Prepare})(), "data": _Data()})()
        self.cfg = type("Cfg", (), {"policy_dt": POLICY_DT})()
        self.policy.motion.time_step_total = self.policy.motion.frames
        self.is_running = False
        self._state = None

    def update_state(self):
        self._state, _ = self.lindy.read()
        self.robot.data.joint_pos = _t().tensor(self._state[0], dtype=_t().float32)

    def start(self):
        self.policy.reset(self._state[3])
        self.is_running = True

    def stop(self):
        self.is_running = False

    def policy_step(self):
        q, dq, _tau, rpy, gyro = self._state
        targets = self.policy.step(q, dq, rpy, gyro)
        self.policy.current_frame = self.policy.frame
        self.policy.cmd_dof_pos = self.policy.cmd_pos
        if self.policy.done:
            self.stop()
        return targets

    def ctrl_step(self, targets):
        self.lindy.set_target(targets.tolist(), STIFFNESS, DAMPING)


def main(argv=None, sdk=None, lines=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", help="folder that passed `lindy_sim2sim.py check` (policy.pt or .onnx, motion.npz)")
    ap.add_argument("--seconds", type=float, help="play only the first SECONDS of the motion")
    ap.add_argument("--go", action="store_true", help="no prompts (yes, x, r): the app's safety box is the yes")
    ap.add_argument("--net", default="127.0.0.1", help="address for Booster's SDK (default 127.0.0.1, as the app)")
    args = ap.parse_args(argv)
    if args.seconds is not None and args.seconds <= 0:
        ap.error("--seconds must be positive")
    lines = lines or sys.stdin
    sys.stdout, sys.stderr = sdkdep.SafeOutput(sys.stdout), sdkdep.SafeOutput(sys.stderr)

    if sdk is None and Path(sys.prefix).resolve() != dep.ROBOT_VENV.resolve():
        py = dep.sim.venv_python(dep.ROBOT_VENV)
        if not py.exists():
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

    policy_file, motion_file = dep.approved_policy(args.policy)
    policy = MimicPolicy(policy_file, motion_file, args.seconds)
    sdkdep._confirm(str(policy_file), args.seconds, None, lines, args.go)

    lindy = sdkdep.Lindy(sdk, args.net)
    try:
        t0 = time.monotonic()
        while lindy.read()[0] is None and time.monotonic() - t0 < sdkdep.FIRST_STATE_WAIT:
            time.sleep(0.05)
        state, _ = lindy.read()
        if state is None:
            print("No rt/low_state from Lindy in %.0f s: is this Lindy, and is Booster's software running?"
                  % sdkdep.FIRST_STATE_WAIT)
            return 1
        if len(state[0]) != len(JOINTS):
            print("Lindy reports %d joints; this is for the 23-joint T1" % len(state[0]))
            return 1
        controller = Controller(policy, lindy)
        sdkdep.warm_up(controller)
        runner = sdkdep.Runner(lindy, controller, lines, None, args.go)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        return runner.run()
    finally:
        lindy.close()


if __name__ == "__main__":
    sys.exit(main())

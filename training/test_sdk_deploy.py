"""lindy_sdk_deploy.py against a fake Booster SDK whose robot is the T1 in MuJoCo, in real time.

The fake behaves like the real SDK where it matters: the LowCmd getter hands back copies, state arrives on the
SDK's own thread, Booster's controller holds Lindy until Custom mode, and Custom mode with no LowCmd is limp.

    external/sim-venv/Scripts/python -m unittest training/test_sdk_deploy.py
    external/sim-venv/Scripts/python training/test_sdk_deploy.py training/policies/boxing_t1   # the whole motion
"""
import copy
import io
import math
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lindy_sim2sim as sim  # noqa: E402

sim.add_deploy_to_path() if hasattr(sim, "add_deploy_to_path") else None
import lindy_sdk_deploy as sdkdep  # noqa: E402

BOXING = sim.REPO / "training" / "policies" / "boxing_t1"


class FakeSdk:
    """The parts of booster_robotics_sdk_python that lindy_sdk_deploy uses, driving a MuJoCo T1."""

    def __init__(self, refuse=()):
        import enum
        sdk = self
        self.refuse = set(refuse)
        self.modes = []
        self.world = None

        class RobotMode(enum.IntEnum):
            kDamping, kPrepare, kWalking, kCustom = 0, 1, 2, 3
        self.RobotMode = RobotMode

        class LowCmdType(enum.IntEnum):
            PARALLEL, SERIAL = 0, 1
        self.LowCmdType = LowCmdType

        class MotorCmd:
            def __init__(self):
                self.mode, self.q, self.dq, self.tau, self.kp, self.kd, self.weight = 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        class LowCmd:
            def __init__(self):
                self.cmd_type = LowCmdType.PARALLEL
                self._motors = []

            @property
            def motor_cmd(self):  # pybind hands back a copy, as the SDK example's write-back pattern says
                return copy.deepcopy(self._motors)

            @motor_cmd.setter
            def motor_cmd(self, v):
                self._motors = copy.deepcopy(list(v))
        self.MotorCmd, self.LowCmd = MotorCmd, LowCmd

        class Factory:
            def Init(self, domain, net):
                pass

        class ChannelFactory:
            _f = Factory()

            @staticmethod
            def Instance():
                return ChannelFactory._f
        self.ChannelFactory = ChannelFactory

        class B1LocoClient:
            def Init(self):
                pass

            def ChangeMode(self, mode):
                name = RobotMode(mode).name[1:]
                if name in sdk.refuse:
                    raise RuntimeError("refused")
                sdk.modes.append(name)
                sdk.world.set_mode(name)

        class B1LowCmdPublisher:
            def InitChannel(self):
                pass

            def Write(self, cmd):
                sdk.world.command(cmd)

            def CloseChannel(self):
                pass

        class B1LowStateSubscriber:
            def __init__(self, cb):
                self.cb = cb

            def InitChannel(self):
                sdk.world.subscribe(self.cb)

            def CloseChannel(self):
                sdk.world.close()
        self.B1LocoClient, self.B1LowCmdPublisher, self.B1LowStateSubscriber = \
            B1LocoClient, B1LowCmdPublisher, B1LowStateSubscriber


class World:
    """MuJoCo T1 in real time. Booster's own controller is stood in for by a PD hold of the starting pose."""

    def __init__(self, cfg, push_at=None):
        import mujoco
        import numpy as np
        from booster_deploy.controllers.mujoco_controller import MujocoController
        self.np, self.mj = np, mujoco
        c = MujocoController.__new__(MujocoController)
        path = c._expand_assets_placeholder(cfg.robot.mjcf_path)
        self.m = mujoco.MjModel.from_xml_path(path)
        self.dt = cfg.mujoco.physics_dt
        self.m.opt.timestep = self.dt
        self.d = mujoco.MjData(self.m)
        prep = cfg.robot.prepare_state
        self.d.qpos[:] = np.concatenate([cfg.mujoco.init_pos, cfg.mujoco.init_quat, prep.joint_pos])
        mujoco.mj_forward(self.m, self.d)
        # settle onto the ground under the stand-in controller
        self.hold = (np.array(prep.joint_pos), np.array(prep.stiffness), np.array(prep.damping))
        self.effort = np.array(cfg.robot.effort_limit)
        self.mode, self.cmd, self.cb = "Prepare", None, None
        self.lock = threading.Lock()
        self.running = True
        self.push_at, self.t = push_at, 0.0
        self.max_tilt = 0.0
        self.custom_without_cmd = False
        for _ in range(int(1.0 / self.dt)):
            self._step()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def subscribe(self, cb):
        self.cb = cb
        self.thread.start()

    def set_mode(self, name):
        with self.lock:
            if name == "Custom" and self.cmd is None:
                self.custom_without_cmd = True
            if name != "Custom":
                q = self.d.qpos[7:].copy()
                self.hold = (q, self.hold[1], self.hold[2])
            self.mode = name

    def command(self, cmd):
        assert cmd.cmd_type == 1, "LowCmd must be SERIAL"
        ms = cmd.motor_cmd
        assert len(ms) == 23
        np = self.np
        with self.lock:
            self.cmd = (np.array([m.q for m in ms]), np.array([m.kp for m in ms]), np.array([m.kd for m in ms]))

    def _step(self):
        np = self.np
        q, dq = self.d.qpos[7:], self.d.qvel[6:]
        with self.lock:
            mode, cmd, hold = self.mode, self.cmd, self.hold
        if mode == "Custom":
            target = cmd if cmd is not None else (q, np.zeros(23), np.zeros(23))
        elif mode == "Damping":
            target = (q, np.zeros(23), np.full(23, 1.0))
        else:
            target = hold
        tq, kp, kd = target
        self.d.ctrl[:] = np.clip(kp * (tq - q) - kd * dq, -self.effort, self.effort)
        if self.push_at is not None and self.push_at <= self.t < self.push_at + 0.3:
            self.d.xfrc_applied[1, 0] = 400.0  # shove the trunk
        else:
            self.d.xfrc_applied[1, 0] = 0.0
        self.mj.mj_step(self.m, self.d)
        self.t += self.dt

    def _loop(self):
        np = self.np
        start = time.perf_counter()
        n = 0
        while self.running:
            self._step()
            n += 1
            w, x, y, z = self.d.qpos[3:7]
            roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
            pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            self.max_tilt = max(self.max_tilt, abs(roll), abs(pitch))
            if self.cb and n % 1 == 0:
                self.cb(_State(self.d.qpos[7:].copy(), self.d.qvel[6:].copy(), (roll, pitch, yaw),
                               tuple(self.d.qvel[3:6])))
            time.sleep(max(0.0, start + n * self.dt - time.perf_counter()))

    def close(self):
        self.running = False


class _M:
    def __init__(self, q, dq):
        self.q, self.dq, self.tau_est = float(q), float(dq), 0.0


class _Imu:
    def __init__(self, rpy, gyro):
        self.rpy, self.gyro = rpy, gyro


class _State:
    def __init__(self, q, dq, rpy, gyro):
        self.motor_state_serial = [_M(a, b) for a, b in zip(q, dq)]
        self.imu_state = _Imu(rpy, gyro)


def run(policy=None, seconds=None, keys="yes\nx\nr\n", hold_only=None, refuse=(), push_at=None, go=False):
    """(exit code, fake sdk, world, output lines)."""
    import lindy_deploy as dep
    pol = mot = None
    if policy:
        pol, mot = dep.approved_policy(policy)
    cfg = dep.make_task(pol, mot, seconds)
    fake = FakeSdk(refuse)
    fake.world = World(cfg, push_at)
    argv = ([str(policy)] if policy else []) + (["--seconds", str(seconds)] if seconds else []) \
        + (["--hold-only", str(hold_only)] if hold_only else []) + (["--go"] if go else [])
    out = io.StringIO()
    real = sys.stdout
    sys.stdout = Tee(real, out)
    try:
        code = sdkdep.main(argv, sdk=fake, lines=io.StringIO(keys))
    finally:
        sys.stdout = real
        fake.world.close()
    return code, fake, fake.world, out.getvalue()


class Tee:
    def __init__(self, *s):
        self.s = s

    def write(self, t):
        for x in self.s:
            x.write(t)

    def flush(self):
        for x in self.s:
            x.flush()


@unittest.skipUnless(BOXING.is_dir() and sim.DEPLOY.is_dir(), "needs training/policies/boxing_t1 and booster_deploy")
class SdkDeployInMujoco(unittest.TestCase):
    def test_boxing_start_plays_and_hands_back(self):
        code, fake, world, out = run(BOXING, seconds=4)
        self.assertEqual(code, 0, out)
        self.assertEqual(fake.modes, ["Custom", "Walking"])
        self.assertFalse(world.custom_without_cmd, "Custom mode was entered before any LowCmd arrived")
        self.assertLess(world.max_tilt, 0.5)
        self.assertIn("done (Lindy is in Walking mode)", out)
        self.assertRegex(out, r"followed the motion to 0\.[01]\d\d rad")

    def test_go_needs_no_keys(self):
        code, fake, world, out = run(BOXING, seconds=2, keys="", go=True)
        self.assertEqual(code, 0, out)
        self.assertEqual(fake.modes, ["Custom", "Walking"])
        self.assertLess(world.max_tilt, 0.5)

    def test_hold_only(self):
        code, fake, world, out = run(None, hold_only=1, keys="yes\nx\n")
        self.assertEqual(code, 0, out)
        self.assertEqual(fake.modes, ["Custom", "Walking"])

    def test_no_x_touches_nothing(self):
        code, fake, world, out = run(BOXING, seconds=1, keys="yes\n")
        self.assertEqual(code, 1)
        self.assertEqual(fake.modes, [])

    def test_refused_custom_mode(self):
        code, fake, world, out = run(BOXING, seconds=1, refuse={"Custom"})
        self.assertEqual(code, 1)
        self.assertEqual(fake.modes, [])
        self.assertIn("refused Custom mode", out)

    def test_refused_walking_falls_back_to_prepare(self):
        code, fake, world, out = run(None, hold_only=0.5, keys="yes\nx\n", refuse={"Walking"})
        self.assertEqual(fake.modes, ["Custom", "Prepare"])
        self.assertIn("Lindy is in Prepare mode", out)
        self.assertEqual(code, 1)

    def test_shove_trips_damping(self):
        code, fake, world, out = run(None, hold_only=6, keys="yes\nx\n", push_at=3.5)
        self.assertEqual(code, 1, out)
        self.assertEqual(fake.modes[-1], "Damping")
        self.assertIn("SAFETY STOP", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        code, fake, world, out = run(Path(sys.argv[1]))
        print("modes:", fake.modes, " most tilted: %.1f deg" % math.degrees(world.max_tilt))
        sys.exit(code)
    unittest.main()

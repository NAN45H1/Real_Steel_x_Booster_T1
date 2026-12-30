"""lindy_sdk_deploy.py's Runner hands Lindy back whatever ends the run. Needs no simulator and no booster_deploy.

    python -m unittest training/test_runner_hand_back.py
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lindy_sdk_deploy as sdkdep  # noqa: E402


class Lindy:
    def __init__(self):
        self.modes = []

    def read(self):
        return ([0.0] * 23, [0.0] * 23, [0.0] * 23, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), 0.0

    def set_target(self, *a):
        pass

    def start_sending(self):
        pass

    def stop_sending(self):
        pass

    def change_mode(self, name):
        self.modes.append(name)
        return True


class Joints(list):
    """What Runner needs of a tensor: picking joints, and a mean distance of 0."""

    def __getitem__(self, i):
        return self

    def __sub__(self, other):
        return self

    def abs(self):
        return self

    def mean(self):
        return 0.0


class Controller:
    """A policy of STEPS steps; `at` (step -> what happens) stands for whatever goes wrong."""
    STEPS = 10

    def __init__(self, at=None):
        pose = NS(joint_pos=[0.0] * 23, stiffness=[1.0] * 23, damping=[1.0] * 23)
        self.robot = NS(cfg=NS(prepare_state=pose), data=NS(real2sim_joint_indexes=None, joint_pos=Joints()))
        self.cfg = NS(policy_dt=0.02)
        self.policy = NS(motion=NS(time_step_total=self.STEPS), current_frame=0, cmd_dof_pos=Joints())
        self.is_running, self.at = False, at or {}

    def update_state(self):
        pass

    def start(self):
        self.is_running = True

    def policy_step(self):
        self.policy.current_frame += 1
        self.at.get(self.policy.current_frame, lambda: None)()
        self.is_running = self.policy.current_frame < self.STEPS

    def ctrl_step(self, targets):
        pass


class Gone:
    """A terminal whose other end (the app) has closed."""

    def write(self, text):
        raise OSError(5, "Input/output error")

    def flush(self):
        raise OSError(5, "Input/output error")


class HandBackTests(unittest.TestCase):
    def play(self, at=None):
        self.lindy, self.controller = Lindy(), Controller(at)
        return sdkdep.Runner(self.lindy, self.controller, None, go=True).run()

    def test_the_whole_motion(self):
        self.assertEqual(self.play(), 0)
        self.assertEqual(self.lindy.modes, ["Custom", "Walking"])

    def test_terminal_gone_mid_motion(self):
        real = sys.stdout
        try:
            self.play({3: lambda: setattr(sys, "stdout", sdkdep.SafeOutput(Gone()))})
        finally:
            sys.stdout = real
        self.assertEqual(self.lindy.modes, ["Custom", "Walking"])

    def test_app_closed_mid_motion_ends_it_early(self):
        pid = [100]
        with mock.patch.object(sdkdep, "parent_pid", lambda: pid[0]):
            self.play({3: lambda: pid.__setitem__(0, 1)})
        self.assertEqual(self.lindy.modes, ["Custom", "Walking"])
        self.assertEqual(self.controller.policy.current_frame, 3)

    def test_policy_error_mid_motion(self):
        def broken():
            raise ValueError("broken policy")
        with self.assertRaisesRegex(ValueError, "broken policy"):
            self.play({3: broken})
        self.assertEqual(self.lindy.modes, ["Custom", "Walking"])


if __name__ == "__main__":
    unittest.main()

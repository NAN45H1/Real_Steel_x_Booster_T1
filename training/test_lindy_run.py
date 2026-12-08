"""lindy_run.py: our own policy step gives booster_deploy's joint targets, and plays boxing in the real-time MuJoCo
fake robot from test_sdk_deploy.py.

    external/sim-venv/bin/python -m unittest training/test_lindy_run.py
"""
import io
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lindy_sim2sim as sim  # noqa: E402
import lindy_deploy as dep  # noqa: E402
import lindy_run as run  # noqa: E402
import test_sdk_deploy as fake  # noqa: E402

BOXING = fake.BOXING


@unittest.skipUnless(BOXING.is_dir() and sim.DEPLOY.is_dir(), "needs training/policies/boxing_t1 and booster_deploy")
class SameAsBoosterDeploy(unittest.TestCase):
    def test_targets_match_booster_deploy_step_by_step(self):
        import torch
        policy_file, motion_file = dep.approved_policy(BOXING)
        cfg = dep.make_task(policy_file, motion_file, 3.0)

        class Theirs(fake.sdkdep.sdk_controller_class()):
            pass
        state = {"s": None}
        lindy = type("L", (), {"read": lambda self: (state["s"], 0.0), "set_target": lambda *a: None})()
        theirs = Theirs(cfg, lindy)
        ours = run.MimicPolicy(policy_file, motion_file, 3.0)
        gen = torch.Generator().manual_seed(0)
        worst = 0.0
        for step in range(150):
            q = (torch.tensor(run.Prepare.joint_pos) + 0.1 * torch.randn(23, generator=gen)).tolist()
            dq = (0.5 * torch.randn(23, generator=gen)).tolist()
            rpy = (0.1 * torch.randn(3, generator=gen)).tolist()
            gyro = (0.3 * torch.randn(3, generator=gen)).tolist()
            state["s"] = (q, dq, [0.0] * 23, tuple(rpy), tuple(gyro))
            theirs.update_state()
            if step == 0:
                theirs.start()
                ours.reset(rpy)
            a = theirs.policy_step()
            b = ours.step(q, dq, rpy, gyro)
            worst = max(worst, float((a - b).abs().max()))
        self.assertLess(worst, 1e-4)


@unittest.skipUnless(BOXING.is_dir() and sim.DEPLOY.is_dir(), "needs training/policies/boxing_t1 and booster_deploy")
class PlaysInMujoco(unittest.TestCase):
    def go(self, seconds, keys="", go=True):
        policy_file, motion_file = dep.approved_policy(BOXING)
        cfg = dep.make_task(policy_file, motion_file, seconds)  # only the MuJoCo fake uses booster_deploy here
        sdk = fake.FakeSdk(())
        sdk.world = fake.World(cfg, None)
        out = io.StringIO()
        real = sys.stdout
        sys.stdout = fake.Tee(real, out)
        try:
            code = run.main([str(BOXING), "--seconds", str(seconds)] + (["--go"] if go else []), sdk=sdk,
                            lines=io.StringIO(keys))
        finally:
            sys.stdout = real
            sdk.world.close()
        return code, sdk, sdk.world, out.getvalue()

    def test_boxing_plays_and_hands_back(self):
        code, sdk, world, out = self.go(4)
        self.assertEqual(code, 0, out)
        self.assertEqual(sdk.modes, ["Custom", "Walking"])
        self.assertLess(world.max_tilt, 0.5)
        self.assertRegex(out, r"followed the motion to 0\.[01]\d\d rad")
        print("our runner: most tilted %.1f deg" % math.degrees(world.max_tilt))

    def test_asks_yes_x_r_without_go(self):
        code, sdk, world, out = self.go(1, keys="yes\n", go=False)
        self.assertEqual(code, 1)
        self.assertEqual(sdk.modes, [])


if __name__ == "__main__":
    unittest.main()

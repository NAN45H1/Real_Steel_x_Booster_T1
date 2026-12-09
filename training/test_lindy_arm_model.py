"""Tests for Lindy's custom-arm model (lindy_arm_model.py). Needs `python training/setup_env.py sim` and Mike's
6 wrist STLs in external/lindy_wrist/:

    external/sim-venv/bin/python -m unittest training/test_lindy_arm_model.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mujoco
import numpy as np

import lindy_arm_model as arm


class LindyArmModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p27, p23 = arm.write_models()
        cls.m27, cls.m23 = (mujoco.MjModel.from_xml_path(str(p)) for p in (p27, p23))
        cls.stock = mujoco.MjModel.from_xml_path(str(arm.STOCK))

    def test_arm_mass_is_the_measured_mass(self):
        for side in ("left", "right"):
            self.assertAlmostEqual(arm.arm_mass(self.m27, side), arm.ARM["total_mass"][side], places=3)

    def test_rigid_file_keeps_the_stock_joints_and_order(self):
        names = lambda m: [m.joint(j).name for j in range(m.njnt)]
        self.assertEqual(names(self.m23), names(self.stock))
        self.assertEqual(self.m23.nu, self.stock.nu)

    def test_wrist_joints_have_motors(self):
        for side in ("left", "right"):
            for j in ("_wrist_roll_joint", "_wrist_pitch_joint"):
                self.assertEqual(self.m27.actuator(side + j).trnid[0], self.m27.joint(side + j).id)
        self.assertEqual(self.m27.njnt, self.stock.njnt + 4)

    def test_wrist_pitch_bends_the_hand_toward_the_palm_on_both_arms(self):
        d = mujoco.MjData(self.m27)
        for side, s in (("left", 1), ("right", -1)):
            hand = self.m27.body(side + "_inspire_hand").id
            d.qpos[:] = self.m27.qpos0
            mujoco.mj_forward(self.m27, d)
            palm = d.xmat[hand].reshape(3, 3) @ [1, 0, 0]
            before = d.xmat[hand].reshape(3, 3) @ [0, s, 0]
            d.qpos[self.m27.joint(side + "_wrist_pitch_joint").qposadr[0]] = 0.5
            mujoco.mj_forward(self.m27, d)
            after = d.xmat[hand].reshape(3, 3) @ [0, s, 0]
            self.assertGreater(np.dot(after - before, palm), 0.3, side)

    def test_both_models_stand(self):
        self.assertTrue(arm.stands(self.m27))
        self.assertTrue(arm.stands(self.m23))


if __name__ == "__main__":
    unittest.main()

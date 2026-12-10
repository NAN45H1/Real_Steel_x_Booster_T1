"""Tests for t1_model.py. Need Booster's T1 model in external/booster_assets (`python training/setup_env.py sim`):

    python -m unittest training/test_t1_model.py
"""
import math
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t1_model as t1

NOTHING = {"total_mass": None, "link_mass": {}, "joint_limits_deg": {}}


class T1Model(unittest.TestCase):
    def setUp(self):
        self.urdf, self.mjcf = ET.parse(t1.URDF).getroot(), ET.parse(t1.MJCF).getroot()

    def test_nothing_measured_changes_nothing(self):
        self.assertEqual(t1.new_masses(self.urdf, NOTHING), {})
        self.assertEqual(t1.new_limits(self.urdf, NOTHING), {})

    def test_weighed_total_goes_into_the_trunk(self):
        before = t1.urdf_masses(self.urdf)
        measured = dict(NOTHING, total_mass=sum(before.values()) + 1.0, link_mass={"left_elbow_yaw_link": 0.4})
        masses = t1.new_masses(self.urdf, measured)
        t1.fix_urdf(self.urdf, masses, {})
        t1.fix_mjcf(self.mjcf, masses, {})
        after = t1.urdf_masses(self.urdf)
        self.assertAlmostEqual(sum(after.values()), measured["total_mass"], places=6)
        self.assertAlmostEqual(after["left_elbow_yaw_link"], 0.4)
        self.assertAlmostEqual(t1.mjcf_masses(self.mjcf)["trunk"], after["trunk"])

    def test_inertia_scales_with_mass(self):
        link = next(l for l in self.urdf.iter("link") if l.get("name") == "right_elbow_yaw_link")
        ixx = float(link.find("inertial/inertia").get("ixx"))
        old = float(link.find("inertial/mass").get("value"))
        t1.fix_urdf(self.urdf, {"right_elbow_yaw_link": 2 * old}, {})
        self.assertAlmostEqual(float(link.find("inertial/inertia").get("ixx")), 2 * ixx)

    def test_implausible_total_stops(self):
        with self.assertRaises(ValueError):
            t1.new_masses(self.urdf, dict(NOTHING, total_mass=50.0))

    def test_limits_go_into_both_files(self):
        limits = t1.new_limits(self.urdf, dict(NOTHING, joint_limits_deg={"left_hip_yaw_joint": [-58, 58]}))
        t1.fix_urdf(self.urdf, {}, limits)
        t1.fix_mjcf(self.mjcf, {}, limits)
        want = (math.radians(-58), math.radians(58))
        for got in (t1.urdf_limits(self.urdf)["left_hip_yaw_joint"], t1.mjcf_limits(self.mjcf)["left_hip_yaw_joint"]):
            self.assertAlmostEqual(got[0], want[0])
            self.assertAlmostEqual(got[1], want[1])

    def test_unknown_names_stop(self):
        with self.assertRaises(KeyError):
            t1.new_masses(self.urdf, dict(NOTHING, link_mass={"left_hand": 0.5}))
        with self.assertRaises(KeyError):
            t1.new_limits(self.urdf, dict(NOTHING, joint_limits_deg={"left_wrist": [-1, 1]}))

    def test_balls_are_added_to_the_urdf(self):
        self.assertFalse(t1.urdf_has_sphere(self.urdf, "left_elbow_yaw_link"))
        t1.add_balls(self.urdf, self.mjcf)
        for link, y in (("left_elbow_yaw_link", 0.216), ("right_elbow_yaw_link", -0.216)):
            l = next(e for e in self.urdf.iter("link") if e.get("name") == link)
            col = [c for c in l.findall("collision") if c.find("geometry/sphere") is not None]
            self.assertEqual(len(col), 1)
            self.assertAlmostEqual(float(col[0].find("geometry/sphere").get("radius")), 0.031)
            self.assertAlmostEqual(float(col[0].find("origin").get("xyz").split()[1]), y)
        self.assertFalse(any("hand ball" in p for p in t1.check(self.urdf, self.mjcf, NOTHING)))

    def test_check_finds_a_weighed_difference(self):
        problems = t1.check(self.urdf, self.mjcf, dict(NOTHING, link_mass={"left_elbow_yaw_link": 0.5}))
        self.assertTrue(any("left_elbow_yaw_link" in p for p in problems))


if __name__ == "__main__":
    unittest.main()

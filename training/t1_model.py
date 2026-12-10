"""Check Booster's official T1 model (T1_23dof.urdf / .xml) against the datasheet and our own measurements, and
write a corrected copy for Isaac Lab and MuJoCo. Runs on any PC with Python 3 (standard library only).

    python training/t1_model.py check                          # URDF vs MJCF vs datasheet vs t1_measured.json
    python training/t1_model.py fix                            # -> T1_23dof_checked.urdf / .xml next to the originals
    python training/t1_to_usd.py                               # then: the checked URDF -> USD (Isaac Lab, NVIDIA PC)

Stock arms: the 23-dof model ends each arm in elbow_yaw_link (Booster's lower forearm and hand ball), which is what
our T1 has. Measured values go in training/t1_measured.json (null = not measured yet, keep Booster's value).

`fix` applies, in this order:
  1. link_mass: each measured link gets its mass; its inertia is scaled by the same factor (same shape, new mass).
  2. total_mass: whatever the whole robot weighs beyond the links' sum goes into the trunk (battery, cables, shell),
     inertia scaled the same way. It stops if the trunk would change by more than TRUNK_MAX_CHANGE.
  3. joint_limits_deg: each measured joint gets that range (both files).
"""
import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
T1_DIR = REPO / "external" / "booster_assets" / "robots" / "T1"
URDF = T1_DIR / "T1_23dof.urdf"
MJCF = T1_DIR / "T1_23dof.xml"
CHECKED_URDF = T1_DIR / "T1_23dof_checked.urdf"   # next to the originals so their mesh paths still resolve
CHECKED_MJCF = T1_DIR / "T1_23dof_checked.xml"
MEASURED = Path(__file__).resolve().parent / "t1_measured.json"

MASS_TOL = 1e-3          # kg
LIMIT_TOL_DEG = 2.0      # deg: datasheet ranges are rounded to whole degrees
TRUNK_MAX_CHANGE = 0.3   # fraction of the trunk's mass; more than that means a wrong measurement, not a fix

# Booster T1 datasheet (developer edition, as published by the reseller QuakeLogic:
# https://quakelogic.net/datasheets/QL-Booster-T1-Humanoid-Robot-for-Developers.pdf), joint ranges in degrees.
# It lists "Wrist +-58"; the 23-dof T1 has no wrist joint and its waist is +-58 deg, so it is read as the waist.
# Hip pitch is only given as "+118" (no lower bound, sign convention unclear), so it is not checked.
DATASHEET_DEG = {
    "waist_yaw_joint": (-58, 58),
    "left_hip_roll_joint": (-21, 88), "right_hip_roll_joint": (-88, 21),
    "left_hip_yaw_joint": (-58, 58), "right_hip_yaw_joint": (-58, 58),
    "left_knee_pitch_joint": (-11, 123), "right_knee_pitch_joint": (-11, 123),
    "left_ankle_pitch_joint": (-50, 20), "right_ankle_pitch_joint": (-50, 20),
    "left_ankle_roll_joint": (-25, 25), "right_ankle_roll_joint": (-25, 25),
}
DATASHEET_TOTAL_MASS = 30.0   # kg, "about 30 kg" (the gripper version)
DATASHEET_KNEE_TORQUE = 130.0  # N m


Limit = tuple[float, float]


def urdf_masses(root: ET.Element) -> dict[str, float]:
    return {l.get("name"): float(l.find("inertial/mass").get("value"))
            for l in root.iter("link") if l.find("inertial") is not None}


def urdf_limits(root: ET.Element) -> dict[str, Limit]:
    return {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
            for j in root.iter("joint") if j.get("type") == "revolute"}


def urdf_efforts(root: ET.Element) -> dict[str, float]:
    return {j.get("name"): float(j.find("limit").get("effort")) for j in root.iter("joint") if j.get("type") == "revolute"}


def mjcf_masses(root: ET.Element) -> dict[str, float]:
    return {b.get("name"): float(b.find("inertial").get("mass")) for b in root.iter("body") if b.find("inertial") is not None}


def mjcf_limits(root: ET.Element) -> dict[str, Limit]:
    out = {}
    for j in root.iter("joint"):
        if j.get("range") is not None:
            lo, hi = (float(x) for x in j.get("range").split())
            out[j.get("name")] = (lo, hi)
    return out


def load_measured(path: Path) -> dict:
    m = json.loads(path.read_text())
    for key in ("total_mass", "link_mass", "joint_limits_deg"):
        if key not in m:
            raise KeyError("%s has no %r" % (path, key))
    return m


def check(urdf: ET.Element, mjcf: ET.Element, measured: dict) -> list[str]:
    """Every disagreement between the URDF, the MJCF, the datasheet and our measurements, one line each."""
    problems = []
    um, mm = urdf_masses(urdf), mjcf_masses(mjcf)
    if set(um) != set(mm):
        problems.append("links only in one file: %s" % sorted(set(um) ^ set(mm)))
    for name in sorted(set(um) & set(mm)):
        if abs(um[name] - mm[name]) > MASS_TOL:
            problems.append("mass %s: URDF %.4f kg, MJCF %.4f kg" % (name, um[name], mm[name]))
    ul, ml = urdf_limits(urdf), mjcf_limits(mjcf)
    if set(ul) != set(ml):
        problems.append("joints only in one file: %s" % sorted(set(ul) ^ set(ml)))
    for name in sorted(set(ul) & set(ml)):
        if any(abs(a - b) > math.radians(0.1) for a, b in zip(ul[name], ml[name])):
            problems.append("range %s: URDF %s, MJCF %s rad" % (name, _r(ul[name]), _r(ml[name])))
    for name, (lo, hi) in DATASHEET_DEG.items():
        if name not in ul:
            raise KeyError("datasheet joint %s is not in the URDF" % name)
        got = tuple(math.degrees(x) for x in ul[name])
        if abs(got[0] - lo) > LIMIT_TOL_DEG or abs(got[1] - hi) > LIMIT_TOL_DEG:
            problems.append("range %s: URDF %s deg, datasheet (%d, %d) deg" % (name, _d(got), lo, hi))
    total = sum(um.values())
    if abs(total - DATASHEET_TOTAL_MASS) > 0.1 * DATASHEET_TOTAL_MASS:
        problems.append("total mass: URDF %.2f kg, datasheet about %.0f kg" % (total, DATASHEET_TOTAL_MASS))
    for knee in ("left_knee_pitch_joint", "right_knee_pitch_joint"):
        if abs(urdf_efforts(urdf)[knee] - DATASHEET_KNEE_TORQUE) > 1.0:
            problems.append("effort %s: URDF %.1f, datasheet %.0f N m" % (knee, urdf_efforts(urdf)[knee], DATASHEET_KNEE_TORQUE))
    if measured["total_mass"] is not None and abs(measured["total_mass"] - total) > 0.2:
        problems.append("total mass: URDF %.2f kg, weighed %.2f kg" % (total, measured["total_mass"]))
    for name, kg in measured["link_mass"].items():
        if kg is not None and abs(kg - um[name]) > 0.01:
            problems.append("mass %s: URDF %.3f kg, weighed %.3f kg" % (name, um[name], kg))
    for name, rng in measured["joint_limits_deg"].items():
        if rng is not None:
            got = tuple(math.degrees(x) for x in ul[name])
            if any(abs(a - b) > LIMIT_TOL_DEG for a, b in zip(got, rng)):
                problems.append("range %s: URDF %s deg, measured %s deg" % (name, _d(got), tuple(rng)))
    return problems


def new_masses(urdf: ET.Element, measured: dict) -> dict[str, float]:
    """Link name -> corrected mass, for every link whose mass changes."""
    masses = urdf_masses(urdf)
    out = {}
    for name, kg in measured["link_mass"].items():
        if kg is not None:
            if name not in masses:
                raise KeyError("link_mass names %s, which the URDF does not have" % name)
            if kg <= 0:
                raise ValueError("link_mass %s must be positive, got %s" % (name, kg))
            out[name] = kg
    if measured["total_mass"] is not None:
        others = sum(out.get(n, m) for n, m in masses.items() if n != "trunk")
        trunk = measured["total_mass"] - others
        if abs(trunk - masses["trunk"]) > TRUNK_MAX_CHANGE * masses["trunk"]:
            raise ValueError("the weighed total %.2f kg would make the trunk %.2f kg (Booster: %.2f kg); check the "
                             "weighing (battery in? stock forearms on?)" % (measured["total_mass"], trunk, masses["trunk"]))
        out["trunk"] = trunk
    return out


def new_limits(urdf: ET.Element, measured: dict) -> dict[str, Limit]:
    """Joint name -> corrected range (rad), for every measured joint."""
    names = urdf_limits(urdf)
    out = {}
    for name, rng in measured["joint_limits_deg"].items():
        if rng is not None:
            if name not in names:
                raise KeyError("joint_limits_deg names %s, which the URDF does not have" % name)
            lo, hi = rng
            if not lo < hi:
                raise ValueError("joint_limits_deg %s: lower %s must be below upper %s" % (name, lo, hi))
            out[name] = (math.radians(lo), math.radians(hi))
    return out


def fix_urdf(root: ET.Element, masses: dict[str, float], limits: dict[str, Limit]) -> None:
    for link in root.iter("link"):
        if link.get("name") in masses:
            m = link.find("inertial/mass")
            scale = masses[link.get("name")] / float(m.get("value"))
            m.set("value", repr(masses[link.get("name")]))
            inertia = link.find("inertial/inertia")
            for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                inertia.set(k, repr(float(inertia.get(k)) * scale))
    for joint in root.iter("joint"):
        if joint.get("name") in limits:
            lo, hi = limits[joint.get("name")]
            joint.find("limit").set("lower", repr(lo))
            joint.find("limit").set("upper", repr(hi))


def fix_mjcf(root: ET.Element, masses: dict[str, float], limits: dict[str, Limit]) -> None:
    for body in root.iter("body"):
        if body.get("name") in masses:
            inertial = body.find("inertial")
            scale = masses[body.get("name")] / float(inertial.get("mass"))
            inertial.set("mass", repr(masses[body.get("name")]))
            key = "diaginertia" if inertial.get("diaginertia") is not None else "fullinertia"
            inertial.set(key, " ".join(repr(float(x) * scale) for x in inertial.get(key).split()))
    for joint in root.iter("joint"):
        if joint.get("name") in limits:
            joint.set("range", "%r %r" % limits[joint.get("name")])


def _r(x: Limit) -> str:
    return "(%.3f, %.3f)" % x


def _d(x: tuple[float, float]) -> str:
    return "(%.1f, %.1f)" % x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "fix"])
    ap.add_argument("--measured", type=Path, default=MEASURED)
    args = ap.parse_args()
    if not URDF.exists():
        sys.exit("%s is missing: run `python training/setup_env.py sim` first" % URDF)
    urdf_tree, mjcf_tree = ET.parse(URDF), ET.parse(MJCF)
    measured = load_measured(args.measured)
    if args.cmd == "check":
        problems = check(urdf_tree.getroot(), mjcf_tree.getroot(), measured)
        print("\n".join(problems) if problems else "no differences")
        return
    masses, limits = new_masses(urdf_tree.getroot(), measured), new_limits(urdf_tree.getroot(), measured)
    fix_urdf(urdf_tree.getroot(), masses, limits)
    fix_mjcf(mjcf_tree.getroot(), masses, limits)
    urdf_tree.write(CHECKED_URDF, xml_declaration=True, encoding="utf-8")
    mjcf_tree.write(CHECKED_MJCF, encoding="utf-8")
    for name, kg in masses.items():
        print("mass  %-26s -> %.3f kg" % (name, kg))
    for name, rng in limits.items():
        print("range %-26s -> %s rad" % (name, _r(rng)))
    print("wrote %s\n      %s" % (CHECKED_URDF, CHECKED_MJCF))


if __name__ == "__main__":
    main()

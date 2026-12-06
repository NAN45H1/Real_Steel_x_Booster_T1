"""Lindy's own T1 model: Booster's T1_23dof.xml with the Inspire RH56DFX hands Lindy wears instead of the stock hands.

Every MuJoCo run here (training on CPU and GPU, lindy_sim2sim.py, lindy_follow.py, lindy_live.py --sim) loads
mjcf_path(), so a policy trains and is checked with the hands' weight at the end of the forearms.

    python training/lindy_robot.py        # writes the model and prints what changed

On Lindy the whole stock lower forearm and hand (everything past the elbow yaw joint: the stock
elbow_yaw_link's shell and ball end) is removed, and the custom wrist (a 3D-printed part with 2 motors) plus the
Inspire hand bolt on in its place. So the model empties elbow_yaw_link (no stock mesh, collision or mass) and hangs
the wrist + hand on it as one body with a mass, a centre of mass and a collision box, starting at the elbow yaw
joint. The elbow yaw joint itself is kept. Until the wrist's specs are in, it is lumped into the hand as rigid mass. Adding the 2 wrist joints to the policy changes its
action and observation size, so that is a separate step once the wrist's axes, ranges and motors are known.

MEASURE AND UPDATE: the numbers below are ESTIMATES from Inspire's published specs (0.54 kg bare hand,
75 x 160 mm), a guess for the wrist, and the stock forearm's geometry, not measured on Lindy. Training randomises the hand mass
by HAND_MASS_SCALE on top, so a policy copes with the estimate being off. To measure (per hand):
  - mass: everything that replaced the stock part (3D-printed wrist, its 2 motors, the hand), on a kitchen scale;
  - MOUNT: from the elbow yaw joint (where the removed part turned) to where the wrist part bolts on (m, 0 if
    it bolts right at the joint);
  - COM: from that bolt face to the balance point of wrist + hand, fingers open (balance it on a pencil);
  - LENGTH: bolt face to middle fingertip, open hand; WIDTH: across the knuckles; THICKNESS: palm.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
T1_DIR = REPO / "external" / "booster_assets" / "robots" / "T1"
STOCK = T1_DIR / "T1_23dof.xml"
LINDY = T1_DIR / "T1_23dof_lindy.xml"   # written next to the stock model so its mesh paths still resolve

HANDS = {                      # ESTIMATES (2026-12-05) from Mike's photos and his 6 STLs of the printed wrist
                               # (uusimmat_kai/43_i..vi, in mm). Not weighed. The wrist (a 56 mm cylinder, a ring, two
                               # motor brackets) then the Inspire hand, held rigid: the policy doesn't drive it (yet).
    "mass": {"left": 1.30, "right": 1.58},   # kg, replacing the stock 0.33 kg part: Mike weighed each wrist+hand
                               # (2026-12-05)
    "mount": 0.0,              # m from the elbow yaw joint along the forearm to the wrist's base
    "com": 0.22,               # m from the wrist's base to the centre of mass (wrist parts ~0.10 out, hand ~0.29)
    "length": 0.40,            # m wrist base -> fingertips: printed stack ~0.21 (STLs) + hand ~0.19
    "width": 0.08,             # m across the palm
    "thickness": 0.056,        # m: the wrist cylinder's diameter
}
HAND_MASS_SCALE = (0.8, 1.2)   # training randomises each hand's mass by this factor (weighed; cables, grip loads)
HAND_SIDES = ("left", "right")  # Mike (2026-12-05): both arms get the wrist and hand (only the left has it so far)
HAND_BODIES = tuple(side + "_inspire_hand" for side in HAND_SIDES)


def build_xml():
    """Booster's T1_23dof.xml plus the hands, as MJCF text."""
    import mujoco
    spec = mujoco.MjSpec.from_file(str(STOCK))
    h = HANDS
    for side in HAND_SIDES:
        sign = 1.0 if side == "left" else -1.0   # the left forearm points along +y, the right along -y
        forearm = spec.body(side + "_elbow_yaw_link")
        for g in list(forearm.geoms):   # the stock lower forearm and hand are gone on Lindy
            spec.delete(g)
        forearm.mass, forearm.inertia, forearm.explicitinertial = 0.01, [1e-6, 1e-6, 1e-6], True  # just the joint's output
        hand = forearm.add_body(name=side + "_inspire_hand", pos=[0.0, sign * h["mount"], 0.0])
        mass = h["mass"][side]
        hand.mass = mass
        hand.ipos = [0.0, sign * h["com"], 0.0]
        # a solid box of the hand's size, for its inertia
        a, b, c = h["thickness"], h["length"], h["width"]
        hand.inertia = [mass / 12 * (b * b + c * c), mass / 12 * (a * a + c * c), mass / 12 * (a * a + b * b)]
        hand.explicitinertial = True
        hand.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[a / 2, b / 2, c / 2], pos=[0.0, sign * b / 2, 0.0],
                      contype=1, conaffinity=1, density=0, rgba=[0.85, 0.85, 0.85, 1.0])
        # the box starts at the elbow yaw joint, inside the upper forearm's collision cylinder: they never touch
        spec.add_exclude(bodyname1=side + "_elbow_pitch_link", bodyname2=side + "_inspire_hand")
    return spec.to_xml()


def mjcf_path():
    """Lindy's model file, written (or rewritten when this file's numbers changed) on first use."""
    xml = build_xml()
    if not LINDY.exists() or LINDY.read_text() != xml:
        _write_atomic(LINDY, xml)
    return LINDY


def _write_atomic(path, text):
    """Write so a process reading the file at the same moment (parallel evals, training) never sees it half-written."""
    import os
    tmp = path.with_name("%s.%d.tmp" % (path.name, os.getpid()))
    tmp.write_text(text)
    os.replace(tmp, path)


STOCK_URDF = T1_DIR / "T1_23dof.urdf"
LINDY_URDF = T1_DIR / "T1_23dof_lindy.urdf"   # for Isaac Lab (isaac_check.py)


def build_urdf():
    """Booster's T1_23dof.urdf with the same hands, as URDF text. Isaac Lab's motion files name 24 bodies, so instead
    of a new link the elbow_yaw_link itself becomes the wrist + hand (same mass, centre of mass, inertia and box as
    the MuJoCo model's hand body, which hangs rigidly from it)."""
    import xml.etree.ElementTree as ET
    root = ET.parse(STOCK_URDF).getroot()
    h = HANDS
    a, b, c = h["thickness"], h["length"], h["width"]
    for side in HAND_SIDES:
        sign = 1.0 if side == "left" else -1.0
        link = root.find("link[@name='%s_elbow_yaw_link']" % side)
        for tag in ("inertial", "visual", "collision"):
            for e in link.findall(tag):
                link.remove(e)
        m = h["mass"][side]
        y0 = sign * h["mount"]
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz="0 %g 0" % (y0 + sign * h["com"]), rpy="0 0 0")
        ET.SubElement(inertial, "mass", value="%g" % m)
        ET.SubElement(inertial, "inertia", ixx="%g" % (m / 12 * (b * b + c * c)), ixy="0", ixz="0",
                      iyy="%g" % (m / 12 * (a * a + c * c)), iyz="0", izz="%g" % (m / 12 * (a * a + b * b)))
        for tag in ("visual", "collision"):
            e = ET.SubElement(link, tag)
            ET.SubElement(e, "origin", xyz="0 %g 0" % (y0 + sign * b / 2), rpy="0 0 0")
            ET.SubElement(ET.SubElement(e, "geometry"), "box", size="%g %g %g" % (a, b, c))
    return ET.tostring(root, encoding="unicode")


def urdf_path():
    """Lindy's URDF, written (or rewritten when this file's numbers changed) on first use."""
    text = build_urdf()
    if not LINDY_URDF.exists() or LINDY_URDF.read_text() != text:
        _write_atomic(LINDY_URDF, text)
    return LINDY_URDF


def main():
    import mujoco
    print("Wrote %s" % urdf_path())
    path = mjcf_path()
    stock, lindy = (mujoco.MjModel.from_xml_path(str(p)) for p in (STOCK, path))
    print("Wrote %s" % path)
    print("Mass: stock %.2f kg, Lindy %.2f kg (wrist+hand %s kg replacing the stock lower forearm)"
          % (stock.body_mass.sum(), lindy.body_mass.sum(), ", ".join("%s %.2f" % (k, HANDS["mass"][k]) for k in HAND_SIDES)))
    print("Joints and order unchanged:", [stock.joint(j).name for j in range(stock.njnt)]
          == [lindy.joint(j).name for j in range(lindy.njnt)])
    return 0


if __name__ == "__main__":
    sys.exit(main())

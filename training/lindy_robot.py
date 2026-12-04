"""Lindy's own T1 model: Booster's T1_23dof.xml with the Inspire RH56DFX hands Lindy wears instead of the stock hands.

Every MuJoCo run here (training on CPU and GPU, lindy_sim2sim.py, lindy_follow.py, lindy_live.py --sim) loads
mjcf_path(), so a policy trains and is checked with the hands' weight at the end of the forearms.

    python training/lindy_robot.py        # writes the model and prints what changed

The hands are a body on each forearm (elbow_yaw_link) with a mass, a centre of mass and a collision box.
Lindy's custom wrist (a 3D-printed part with 2 motors) sits between the forearm and the hand; until its
specs are in, it is lumped into the hand as rigid mass. Adding the 2 wrist joints to the policy changes its
action and observation size, so that is a separate step once the wrist's axes, ranges and motors are known.

MEASURE AND UPDATE: the numbers below are ESTIMATES from Inspire's published specs (0.54 kg bare hand,
75 x 160 mm), a guess for the wrist, and the stock forearm's geometry, not measured on Lindy. Training randomises the hand mass
by HAND_MASS_SCALE on top, so a policy copes with the estimate being off. To measure (per hand):
  - mass: everything past the stock forearm (3D-printed wrist, its 2 motors, the hand), on a kitchen scale;
  - MOUNT: from the elbow joint's centre to where the wrist part bolts on, along the forearm (m);
  - COM: from that bolt face to the balance point of wrist + hand, fingers open (balance it on a pencil);
  - LENGTH: bolt face to middle fingertip, open hand; WIDTH: across the knuckles; THICKNESS: palm.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
T1_DIR = REPO / "external" / "booster_assets" / "robots" / "T1"
STOCK = T1_DIR / "T1_23dof.xml"
LINDY = T1_DIR / "T1_23dof_lindy.xml"   # written next to the stock model so its mesh paths still resolve

HANDS = {                      # ESTIMATES, see the docstring. The custom wrist (3D-printed part + 2 motors) is
                               # included as part of the hand, held rigid: the policy doesn't drive it (yet).
    "mass": 0.80,              # kg added per arm: Inspire RH56DFX 0.54 kg + wrist ~0.25 kg, minus the stock hand end
    "mount": 0.19,             # m from the elbow_yaw_link origin along the forearm to the wrist's base
    "com": 0.10,               # m from the wrist's base to the wrist+hand centre of mass
    "length": 0.23,            # m wrist base -> fingertips (wrist ~0.06 + hand 0.17)
    "width": 0.075,            # m across the palm
    "thickness": 0.045,        # m
}
HAND_MASS_SCALE = (0.5, 1.5)   # training randomises each hand's mass by this factor (the estimate may be off)
HAND_BODIES = ("left_inspire_hand", "right_inspire_hand")


def build_xml():
    """Booster's T1_23dof.xml plus the hands, as MJCF text."""
    import mujoco
    spec = mujoco.MjSpec.from_file(str(STOCK))
    h = HANDS
    for side, sign in (("left", 1.0), ("right", -1.0)):   # the left forearm points along +y, the right along -y
        forearm = spec.body(side + "_elbow_yaw_link")
        hand = forearm.add_body(name=side + "_inspire_hand", pos=[0.0, sign * h["mount"], 0.0])
        hand.mass = h["mass"]
        hand.ipos = [0.0, sign * h["com"], 0.0]
        # a solid box of the hand's size, for its inertia
        a, b, c = h["thickness"], h["length"], h["width"]
        hand.inertia = [h["mass"] / 12 * (b * b + c * c), h["mass"] / 12 * (a * a + c * c), h["mass"] / 12 * (a * a + b * b)]
        hand.explicitinertial = True
        hand.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[a / 2, b / 2, c / 2], pos=[0.0, sign * b / 2, 0.0],
                      contype=1, conaffinity=1, density=0, rgba=[0.85, 0.85, 0.85, 1.0])
    return spec.to_xml()


def mjcf_path():
    """Lindy's model file, written (or rewritten when this file's numbers changed) on first use."""
    xml = build_xml()
    if not LINDY.exists() or LINDY.read_text() != xml:
        LINDY.write_text(xml)
    return LINDY


def main():
    import mujoco
    path = mjcf_path()
    stock, lindy = (mujoco.MjModel.from_xml_path(str(p)) for p in (STOCK, path))
    print("Wrote %s" % path)
    print("Mass: stock %.2f kg, Lindy %.2f kg (+%.2f kg per hand, ESTIMATED)"
          % (stock.body_mass.sum(), lindy.body_mass.sum(), HANDS["mass"]))
    print("Joints and order unchanged:", [stock.joint(j).name for j in range(stock.njnt)]
          == [lindy.joint(j).name for j in range(lindy.njnt)])
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Lindy's real arms in MuJoCo: Booster's T1_23dof.xml with the stock forearm removed and Lindy's custom
3D-printed wrist (two Ti5 motors) and Inspire hand on BOTH arms, built from the wrist's own STL files.

A new, separate model: lindy_robot.py (the model training uses today) is untouched.

    python training/lindy_arm_model.py            # writes the models, prints masses, joints, and checks it stands
    python training/lindy_arm_model.py --render   # also saves pictures of the arm to training/logs/lindy_arm_*.png

Two files are written next to the stock model, so its mesh paths still resolve:
  T1_23dof_lindy_arms.xml    25+2 = 27 joints: the 23 stock joints plus wrist roll and wrist pitch on each arm
                             (each with a motor actuator), named <side>_wrist_roll_joint, <side>_wrist_pitch_joint.
  T1_23dof_lindy_arms23.xml  the same body, wrists held rigid: the 23 stock joints in the stock order, so today's
                             23-joint policies can run on it unchanged.
In the 27-joint file MuJoCo orders joints by the body tree, so each arm's wrist joints come right after its
elbow_yaw joint: index joints by name, not by Booster's 23-joint order.

How the wrist goes together (read off the 6 STLs in uusimmat_kai.zip and Mike's photos):
  elbow_yaw_link (elbow bend; the forearm points along +y on the left arm, -y on the right)
    43_i   tube, 56 mm across, 67 mm long, along the forearm. Holds the big motor, Ti5 CRA-RI40-52.
  wrist roll joint: the big motor turns about the forearm axis (twist, like turning a door handle).
    43_ii  flange that bolts on the big motor's 52 mm output, with a tab into 43_iii.
    43_iii housing, 46 mm across, across the forearm. Holds the small motor, Ti5 CRA-RI30-40.
  wrist pitch joint: the small motor bends the hand toward the palm and back.
    43_iv  L bracket from the small motor's output to the hand's mounting face.
    43_v, 43_vi  half rings that clamp the hand's round base.
    Inspire hand (no CAD here, so built from boxes and capsules: palm and five fingers, held open).

ESTIMATES, to MEASURE on Lindy and then update the numbers in ARM (each is marked ESTIMATE below):
  - where the tube starts from the elbow axis (photo: about 45 mm), and so where both wrist axes are;
  - wrist joint ranges (printed parts and cables limit them, not the motors);
  - which way is positive on each joint (here: roll + = counter-clockwise seen from the hand, both arms;
    pitch + = hand bends toward the palm), and the zero position (here: in the T-pose the palm faces forward, toward the side the elbow
    bends to, thumb up). The photos show the small motor's axis parallel to the elbow's, so pitch bends the
    hand the same way the elbow bends the forearm;
  - how the measured mass splits between motors, prints and hand (only the totals were measured);
  - the big motor's gear ratio (51 or 101, unknown), so its torque; motor rotor inertia (armature);
  - the hand's size (photo: about 180 mm from its mounting face to the fingertips).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
T1_DIR = REPO / "external" / "booster_assets" / "robots" / "T1"
STOCK = T1_DIR / "T1_23dof.xml"
OUT_27 = T1_DIR / "T1_23dof_lindy_arms.xml"
OUT_23 = T1_DIR / "T1_23dof_lindy_arms23.xml"
# Mike's wrist STLs (uusimmat_kai.zip). Not committed: the robot repo is public and the design is not ours to
# publish. Put the 6 files here (external/ is git-ignored).
STL_DIR = REPO / "external" / "lindy_wrist"
STL_PARTS = ("43_i_35", "43_ii", "43_iii", "43_iv", "43_v", "43_vi")

# All lengths in m, along the forearm from the elbow_yaw joint axis unless said otherwise.
ARM = {
    "tube_start": 0.045,          # ESTIMATE (photo): elbow axis -> start of tube 43_i
    "tube_length": 0.067,         # 43_i (STL)
    # roll axis = end of the tube (big motor's output face); pitch axis = centre of 43_iii's motor bore.
    # From the STLs: 43_ii disc 6 mm, tab overlap 5 mm, 43_iii stub 12.8 mm + 22 mm to the bore centre.
    "roll_to_pitch": 0.0458,
    "pitch_to_mount": 0.0465,     # 43_iv: pivot -> hand mounting face (STL)
    "hand_palm": 0.100,           # ESTIMATE: mounting face -> knuckles
    "hand_finger": 0.080,         # ESTIMATE: knuckles -> middle fingertip (photo: ~180 mm mount -> tip in all)
    "hand_width": 0.075,          # ESTIMATE: across the knuckles (Inspire's published size)
    "hand_thickness": 0.035,      # ESTIMATE
    "roll_range": (-1.57, 1.57),  # ESTIMATE: cables and prints, not measured
    "pitch_range": (-1.0, 1.0),   # ESTIMATE: 43_iv clears 43_iii to about +-57 deg in the STLs; not measured
    # Ti5 datasheet (peak torque). Big motor's ratio is unknown: 8.3 Nm at 51:1 is the safe (lower) choice.
    "roll_torque": 8.3,           # CRA-RI40-52, peak at 51:1 (11 Nm at 101:1)
    "pitch_torque": 4.8,          # CRA-RI30-40-PRO-2-101, peak
    "armature": 0.01,             # ESTIMATE: rotor inertia x ratio^2, not in the datasheet
    # Masses (kg). Totals per arm are MEASURED (Mike, 2026-12-05); the split is ESTIMATED.
    "total_mass": {"left": 1.30, "right": 1.58},   # left Inspire RH56DFX, right RH56DTP-2R
    "big_motor": 0.40,            # Ti5 CRA-RI40-52: datasheet 0.32-0.46
    "small_motor": 0.27,          # Ti5 CRA-RI30-40: datasheet ~0.27
    "print_density": 1240 * 0.6,  # ESTIMATE: PLA 1240 kg/m^3 at ~60 % effective fill
}


def stl_volume(path):
    """Volume (m^3) of a closed binary STL in mm."""
    raw = path.read_bytes()
    n = int.from_bytes(raw[80:84], "little")
    if len(raw) != 84 + 50 * n:
        raise ValueError("%s is not a binary STL" % path)
    tri = np.frombuffer(raw[84:], dtype=np.dtype([("n", "<3f4"), ("v", "<3f4", (3,)), ("a", "<u2")]))["v"]
    tri = tri.astype(np.float64) / 1000.0
    return abs(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6.0


def pad3(size):
    """MjSpec wants 3 sizes (MuJoCo 3.3.x); a cylinder uses 2 and a sphere 1."""
    return list(size) + [0.0] * (3 - len(size))


def masses(side):
    """Mass (kg) of each piece on one arm; the hand gets what's left of the measured total."""
    a = ARM
    prints = {p: stl_volume(STL_DIR / (p + ".stl")) * a["print_density"] for p in STL_PARTS}
    m = {"big_motor": a["big_motor"], "small_motor": a["small_motor"], **prints}
    m["hand"] = a["total_mass"][side] - sum(m.values())
    if m["hand"] <= 0.3:
        raise ValueError("%s hand would weigh %.2f kg: the mass split is wrong" % (side, m["hand"]))
    return m


def check_stls():
    missing = [p for p in STL_PARTS if not (STL_DIR / (p + ".stl")).exists()]
    if missing:
        raise SystemExit("Missing wrist STLs %s in %s. Unzip Mike's uusimmat_kai.zip there." % (missing, STL_DIR))


def build_spec(wrist_joints):
    """MjSpec of the T1 with Lindy's arms. wrist_joints=False holds both wrists rigid (23 joints)."""
    import mujoco
    check_stls()
    spec = mujoco.MjSpec.from_file(str(STOCK))
    for p in STL_PARTS:
        spec.add_mesh(name="lindy_" + p, file=str(STL_DIR / (p + ".stl")), scale=[0.001] * 3)

    a = ARM
    white, black, grey = [0.92, 0.92, 0.92, 1], [0.12, 0.12, 0.12, 1], [0.35, 0.35, 0.37, 1]
    BOX, CAP, CYL, MESH = (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE,
                           mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_MESH)
    q_y = [0.7071068, 0.7071068, 0, 0]     # a cylinder's / capsule's z axis -> the forearm (y)

    def visual(body, mesh, pos, quat=(1, 0, 0, 0), rgba=white):
        body.add_geom(type=MESH, meshname="lindy_" + mesh, pos=pos, quat=list(quat), rgba=rgba,
                      contype=0, conaffinity=0, group=1, density=0, mass=0)

    def mass_geom(body, kind, size, pos, mass, quat=(1, 0, 0, 0)):
        """Invisible solid that carries a piece's mass and inertia (MuJoCo sums them into the body)."""
        body.add_geom(type=kind, size=pad3(size), pos=pos, quat=list(quat), mass=mass, contype=0, conaffinity=0,
                      group=3, rgba=[0, 0, 0, 0])

    def collider(body, kind, size, pos, quat=(1, 0, 0, 0), fromto=None):
        g = body.add_geom(type=kind, size=pad3(size), pos=pos, quat=list(quat), density=0, mass=0,
                          contype=1, conaffinity=1, group=3, rgba=[0.4, 0.4, 0.4, 0])
        if fromto is not None:
            g.fromto = fromto

    for side, s in (("left", 1.0), ("right", -1.0)):   # s: the forearm's direction along y
        m = masses(side)
        forearm = spec.body(side + "_elbow_yaw_link")
        # Take the stock forearm off: its geoms and its mass. The body keeps only the elbow bend joint.
        for g in list(forearm.geoms):
            spec.delete(g)
        forearm.explicitinertial = False
        forearm.mass, forearm.ipos, forearm.inertia = 0, [0, 0, 0], [0, 0, 0]
        # The right arm's printed parts are the left's turned a half turn about z (x -> -x, y -> -y), so they
        # reuse the left's placements. Joint axes are written in that turned frame: on the right, roll is
        # about -y of the forearm, the mirror of the left.
        q_side = [1, 0, 0, 0] if s > 0 else [0, 0, 0, 1]
        mount = forearm.add_body(name=side + "_wrist_mount", quat=q_side)

        y0, L = a["tube_start"], a["tube_length"]
        visual(mount, "43_i_35", [0, y0, 0])
        mount.add_geom(type=CYL, size=pad3([0.024, (y0 - 0.012) / 2]), pos=[0, 0.012 + (y0 - 0.012) / 2, 0], quat=q_y,
                       rgba=black, contype=0, conaffinity=0, group=1, density=0, mass=0)   # adapter to the elbow
        mass_geom(mount, CYL, [0.026, 0.0275], [0, y0 + L - 0.0275, 0], m["big_motor"] + m["43_i_35"], q_y)
        collider(mount, CYL, [0.029, L / 2 + 0.01], [0, y0 + L / 2 - 0.01, 0], q_y)

        roll = mount.add_body(name=side + "_wrist_roll_link", pos=[0, y0 + L, 0])
        if wrist_joints:
            roll.add_joint(name=side + "_wrist_roll_joint", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
                           range=list(a["roll_range"]), armature=a["armature"])
        visual(roll, "43_ii", [0, 0.006, 0])
        yp = a["roll_to_pitch"]
        # 43_iii: its bore axis (STL z) is the pitch axis, parallel to the elbow's (z); bore centre is 22 mm
        # past its STL origin.
        visual(roll, "43_iii", [0, yp - 0.022, 0])
        mass_geom(roll, CYL, [0.020, 0.025], [0, yp, 0], m["small_motor"] + m["43_iii"] + m["43_ii"])
        collider(roll, CYL, [0.023, 0.035], [0, yp, 0])

        pitch = roll.add_body(name=side + "_wrist_pitch_link", pos=[0, yp, 0])
        if wrist_joints:
            # + bends the hand toward the palm (the palm faces +x, forward in the T-pose, on both arms).
            pitch.add_joint(name=side + "_wrist_pitch_joint", type=mujoco.mjtJoint.mjJNT_HINGE,
                            axis=[0, 0, -s], range=list(a["pitch_range"]), armature=a["armature"])
        # 43_iv: pivot at STL y 32 mm about its STL x axis (turned onto z); its output plate's inner face
        # (STL x 38 mm) sits on the small motor's end (43_iii z 35 mm), which puts the hand on the forearm axis.
        visual(pitch, "43_iv", [0, -0.032, -0.003], quat=[0.7071068, 0, -0.7071068, 0])
        ym = a["pitch_to_mount"]
        visual(pitch, "43_v", [0, ym + 0.004, 0.004])
        visual(pitch, "43_vi", [0, ym + 0.004, 0.004], quat=[0.5, -0.5, -0.5, -0.5])
        mass_geom(pitch, BOX, [0.02, 0.02, 0.02], [0, 0.025, 0.01], m["43_iv"] + m["43_v"] + m["43_vi"])

        # Inspire hand: palm (box) and five fingers (capsules), open. It is built in the forearm frame (the
        # mount's half turn undone), fingers along s*y, palm facing +x (forward), thumb up (+z), so the right
        # hand is the left's mirror image.
        hp, hf, hw, ht = a["hand_palm"], a["hand_finger"], a["hand_width"], a["hand_thickness"]
        hand = pitch.add_body(name=side + "_inspire_hand", pos=[0, ym, 0.004], quat=q_side)
        hand.add_geom(type=CYL, size=pad3([0.024, 0.008]), pos=[0, s * 0.008, 0], quat=q_y, rgba=grey,
                      contype=0, conaffinity=0, group=1, density=0, mass=0)              # round base
        hand.add_geom(type=BOX, size=[ht / 2, (hp - 0.016) / 2, hw / 2], pos=[0, s * (0.016 + (hp - 0.016) / 2), 0],
                      rgba=white, contype=1, conaffinity=1, group=1, density=0, mass=0)  # palm
        for dz, length in ((-0.027, 0.060), (-0.009, 0.072), (0.009, 0.080), (0.027, 0.074)):  # little..index
            hand.add_geom(type=CAP, size=[0.0085, 0, 0], fromto=[0, s * hp, dz, 0, s * (hp + length - 0.0085), dz],
                          rgba=black, contype=1, conaffinity=1, group=1, density=0, mass=0)
        hand.add_geom(type=CAP, size=[0.0095, 0, 0],
                      fromto=[0.008, s * 0.045, hw / 2, 0.02, s * 0.085, hw / 2 + 0.035],
                      rgba=black, contype=1, conaffinity=1, group=1, density=0, mass=0)       # thumb
        # Hand mass as a solid box of the hand's size (palm + half the fingers' length past the knuckles).
        mass_geom(hand, BOX, [ht / 2, (hp + hf / 2) / 2, hw / 2], [0, s * (hp + hf / 2) / 2, 0], m["hand"])

        if wrist_joints:
            spec.add_actuator(name=side + "_wrist_roll_joint", target=side + "_wrist_roll_joint",
                              trntype=mujoco.mjtTrn.mjTRN_JOINT, forcelimited=True,
                              forcerange=[-a["roll_torque"], a["roll_torque"]])
            spec.add_actuator(name=side + "_wrist_pitch_joint", target=side + "_wrist_pitch_joint",
                              trntype=mujoco.mjtTrn.mjTRN_JOINT, forcelimited=True,
                              forcerange=[-a["pitch_torque"], a["pitch_torque"]])
    return spec


def write_models():
    """Write both model files (only when their text changed) and return their paths."""
    out = {}
    for path, joints in ((OUT_27, True), (OUT_23, False)):
        xml = build_spec(joints).to_xml()
        if not path.exists() or path.read_text() != xml:
            path.write_text(xml)
        out[joints] = path
    return out[True], out[False]


def arm_mass(model, side):
    """Mass (kg) of everything from the elbow_yaw link out."""
    root = model.body(side + "_elbow_yaw_link").id
    ids = [b for b in range(model.nbody) if b == root or _has_ancestor(model, b, root)]
    return float(model.body_mass[ids].sum())


def _has_ancestor(model, b, root):
    while b:
        b = model.body_parentid[b]
        if b == root:
            return True
    return False


def stands(model, seconds=2.0):
    """Hold the stock standing pose with PD on every joint for a few seconds; True if the trunk stays up."""
    import mujoco
    data = mujoco.MjData(model)
    data.qpos[2] = 0.72
    mujoco.mj_forward(model, data)
    jnt = model.actuator_trnid[:, 0]                 # actuators are not in joint order in the 27-joint file
    qa, va = model.jnt_qposadr[jnt], model.jnt_dofadr[jnt]
    q0 = data.qpos[qa].copy()
    for _ in range(int(seconds / model.opt.timestep)):
        data.ctrl[:] = np.clip(100 * (q0 - data.qpos[qa]) - 3 * data.qvel[va], -model.actuator_forcerange[:, 1],
                               model.actuator_forcerange[:, 1])
        mujoco.mj_step(model, data)
    return data.qpos[2] > 0.5


def render(path27):
    """Pictures of the new arms: whole robot from the front, and the left wrist up close."""
    import mujoco
    from PIL import Image
    model = mujoco.MjModel.from_xml_path(str(path27))
    data = mujoco.MjData(model)
    data.qpos[2] = 0.72
    mujoco.mj_forward(model, data)
    logs = REPO / "training" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    model.vis.global_.offwidth, model.vis.global_.offheight = 960, 720
    r = mujoco.Renderer(model, 720, 960)
    cam = mujoco.MjvCamera()
    shots = {"front": (data.xpos[model.body("trunk").id] + [0, 0, 0.05], 1.8, 160, -10),
             "wrist": (data.xpos[model.body("left_wrist_roll_link").id], 0.38, 200, -30)}
    saved = []
    for name, (look, dist, az, el) in shots.items():
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, dist, az, el
        r.update_scene(data, cam)
        p = logs / ("lindy_arm_%s.png" % name)
        Image.fromarray(r.render()).save(p)
        saved.append(p)
    return saved


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--render", action="store_true", help="save pictures to training/logs/")
    args = ap.parse_args()
    import mujoco
    p27, p23 = write_models()
    stock = mujoco.MjModel.from_xml_path(str(STOCK))
    m27, m23 = (mujoco.MjModel.from_xml_path(str(p)) for p in (p27, p23))
    print("Wrote %s\n      %s" % (p27, p23))
    for side in ("left", "right"):
        parts = masses(side)
        print("%s arm past the elbow: %.2f kg (measured %.2f), hand %.2f kg"
              % (side, arm_mass(m27, side), ARM["total_mass"][side], parts["hand"]))
    print("Whole robot: stock %.2f kg, Lindy's arms %.2f kg" % (stock.body_mass.sum(), m27.body_mass.sum()))
    names23 = [m23.joint(j).name for j in range(m23.njnt)]
    print("23-joint file has the stock joints in the stock order:",
          names23 == [stock.joint(j).name for j in range(stock.njnt)])
    print("27-joint file wrist joints:", [m27.joint(j).name for j in range(m27.njnt) if "wrist" in m27.joint(j).name])
    print("Stands for 2 s (PD hold): 27-joint %s, 23-joint %s" % (stands(m27), stands(m23)))
    if args.render:
        for p in render(p27):
            print("Saved", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())

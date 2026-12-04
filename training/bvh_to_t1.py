"""Mocap BVH clips (LAFAN1) -> Booster T1 motion CSVs for a general policy's motion library.

    python training/bvh_to_t1.py external/lafan1/bvh --out training/motions/lafan1_csv
    python training/lindy_mj_train.py motion training/motions/lafan1_csv --library lafan1

It goes through the same retargeter as a Rokoko suit take (rokoko_to_t1.py), so the policy trains on
motions with the same retargeting as the live suit gives it. Each BVH joint becomes the suit bone at
the same place on the body; the frame where the person stands most still, straight and flat-footed is
the "standing straight" reference a suit take starts with.

Every clip is cut into CHUNK_SECONDS pieces, and a piece is kept only if the T1 could plausibly do it:
trunk above MIN_TRUNK_HEIGHT and tilted less than MAX_TILT_DEG (no crawling, lying or falls), and at
least one foot near the floor (no long flights).

LAFAN1 (github.com/ubisoft/ubisoft-laforge-animation-dataset) is CC BY-NC-ND 4.0: fine for training
here, but the retargeted motions are derived data, so they stay out of git (training/motions/ is ignored).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rokoko_to_t1 as rt  # noqa: E402

# LAFAN1 joint -> the suit bone at the same place on the body
LAFAN1_BONES = {"spine": "Spine1", "neck": "Neck"}
for _s, _S in (("left", "Left"), ("right", "Right")):
    LAFAN1_BONES.update({_s + "UpperArm": _S + "Arm", _s + "LowerArm": _S + "ForeArm", _s + "Hand": _S + "Hand",
                         _s + "UpLeg": _S + "UpLeg", _s + "Leg": _S + "Leg", _s + "Foot": _S + "Foot",
                         _s + "Toe": _S + "Toe"})

CHUNK_SECONDS = 10.0
MIN_CHUNK_SECONDS = 3.0
MIN_TRUNK_HEIGHT = 0.50   # m; the T1 stands at about 0.68
MAX_TILT_DEG = 45.0
MAX_FLIGHT_SECONDS = 0.3  # both soles off the floor
FOOT_CONTACT = 0.04       # m above the floor counts as touching it


def parse_bvh(path):
    """-> (joint names, parents, offsets (J, 3), channels per joint, frame time, motion (F, C))."""
    names, parents, offsets, channels = [], [], [], []
    stack, lines = [], Path(path).read_text().split("\n")
    i = 0
    while i < len(lines):
        tok = lines[i].split()
        i += 1
        if not tok:
            continue
        if tok[0] in ("ROOT", "JOINT"):
            names.append(tok[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(None)
            channels.append([])
            stack.append(len(names) - 1)
            cur = len(names) - 1
        elif tok[0] == "End":
            stack.append(None)
            cur = None
        elif tok[0] == "OFFSET" and cur is not None:
            offsets[cur] = [float(x) for x in tok[1:4]]
        elif tok[0] == "CHANNELS" and cur is not None:
            channels[cur] = tok[2:]
        elif tok[0] == "}":
            stack.pop()
            cur = next((s for s in reversed(stack) if s is not None), None) if stack else None
        elif tok[0] == "MOTION":
            break
    frames = int(lines[i].split()[1])
    dt = float(lines[i + 1].split()[2])
    data = np.array([[float(x) for x in ln.split()] for ln in lines[i + 2:i + 2 + frames]])
    return names, parents, np.array(offsets), channels, dt, data


def bvh_positions(path):
    """World positions {joint: (F, 3)} (BVH units and axes) and the frame rate."""
    from scipy.spatial.transform import Rotation
    names, parents, offsets, channels, dt, data = parse_bvh(path)
    F = len(data)
    pos, rot = [None] * len(names), [None] * len(names)
    col = 0
    for j, ch in enumerate(channels):
        cols = {c: data[:, col + k] for k, c in enumerate(ch)}
        col += len(ch)
        order = "".join(c[0] for c in ch if c.endswith("rotation"))
        angles = np.stack([cols[a + "rotation"] for a in order], axis=1) if order else np.zeros((F, 0))
        local = Rotation.from_euler(order.upper(), angles, degrees=True) if order else Rotation.identity(F)
        if parents[j] < 0:
            pos[j] = np.stack([cols["Xposition"], cols["Yposition"], cols["Zposition"]], axis=1)
            rot[j] = local
        else:
            p = parents[j]
            pos[j] = pos[p] + rot[p].apply(offsets[j])
            rot[j] = rot[p] * local
    return dict(zip(names, pos)), 1.0 / dt


def suit_bones(joints, up_axis=1):
    """BVH joint positions -> suit bone positions in Rokoko's Y-up layout (what rokoko_to_t1 reads)."""
    out = {}
    for bone, joint in LAFAN1_BONES.items():
        v = joints[joint]
        out[bone] = v if up_axis == 1 else v[:, [0, 2, 1]]
    return out


def standing_frame(pos):
    """The frame most like standing still and straight with both feet flat on the floor (suit calibration)."""
    up = lambda b: pos[b][:, 1]  # noqa: E731 (Y-up)
    floor = min(up("leftToe").min(), up("rightToe").min())
    speed = sum(np.linalg.norm(np.gradient(pos[b], axis=0), axis=1) for b in pos)
    pelvis = (pos["leftUpLeg"] + pos["rightUpLeg"]) / 2
    height = pelvis[:, 1] - floor
    spine = pos["neck"] - pelvis
    lean = 1.0 - spine[:, 1] / np.linalg.norm(spine, axis=1)
    feet = sum(abs(up(b) - floor) for b in ("leftToe", "rightToe"))
    knee_bend = sum(np.linalg.norm(pos[s + "Foot"] - pos[s + "UpLeg"], axis=1) for s in ("left", "right"))
    score = (speed / np.median(speed) + 5 * lean + feet / np.median(height) * 5
             - 2 * height / height.max() - 2 * knee_bend / knee_bend.max())
    return int(np.argmin(score))


def put_on_floor(rows, robot):
    """Shift a piece so its feet stand on the floor. The retargeter lifts a whole clip so its single lowest
    sole touches the floor; IK noise then leaves the rest a few cm up. Here the floor is where the lowest
    sole is most of the time (its 25th percentile: in a walk one foot is almost always down)."""
    soles = np.array([robot.lowest_sole(np.concatenate([r[0:3], r[[6, 3, 4, 5]], r[7:]])) for r in rows])
    rows = rows.copy()
    lift = np.percentile(soles, 25)
    rows[:, 2] -= lift
    return rows, soles - lift


def chunk_ok(rows, soles):
    """Whether the T1 could plausibly do these CSV rows: trunk high and upright enough, feet on the floor."""
    from scipy.spatial.transform import Rotation
    if rows[:, 2].min() < MIN_TRUNK_HEIGHT:
        return False, "trunk %.2f m" % rows[:, 2].min()
    up = Rotation.from_quat(rows[:, 3:7]).apply([0.0, 0.0, 1.0])
    tilt = np.degrees(np.arccos(np.clip(up[:, 2], -1, 1))).max()
    if tilt > MAX_TILT_DEG:
        return False, "tilt %.0f deg" % tilt
    air = soles > FOOT_CONTACT
    longest, run = 0, 0
    for a in air:
        run = run + 1 if a else 0
        longest = max(longest, run)
    if longest / rt.FPS > MAX_FLIGHT_SECONDS:
        return False, "%.1f s in the air" % (longest / rt.FPS)
    return True, ""


def convert(bvh, out_dir, robot):
    joints, fps = bvh_positions(bvh)
    pos = suit_bones(joints)
    t = np.arange(len(pos["spine"])) / fps
    pos = rt.resample(t, pos)
    ref = standing_frame(pos)
    rows, scale = rt.retarget(pos, robot, ref=ref)
    n = int(CHUNK_SECONDS * rt.FPS)
    kept, total = 0, 0
    for k, start in enumerate(range(0, len(rows), n)):
        piece = rows[start:start + n]
        if len(piece) < MIN_CHUNK_SECONDS * rt.FPS:
            continue
        total += 1
        piece, soles = put_on_floor(piece, robot)
        ok, why = chunk_ok(piece, soles)
        if not ok:
            continue
        rt.write_csv(piece, Path(out_dir) / ("%s_%03d.csv" % (Path(bvh).stem, k)))
        kept += 1
    return kept, total, scale, ref / rt.FPS


def write_take(bvh, out, seconds, calibration=1.0):
    """A BVH clip as a suit take (rokoko_to_t1.py record's .jsonl, metres, Y-up): the clip's standing frame
    held for `calibration` s, as a suit wearer stands to calibrate, then the clip from there for `seconds`.
    `lindy_follow.py take` plays it through the live retargeter, frame by frame, as if live."""
    import json
    joints, fps = bvh_positions(bvh)
    pos = suit_bones(joints)
    pos = rt.resample(np.arange(len(pos["spine"])) / fps, pos)
    n = int(seconds * rt.FPS)
    head = max(1, len(pos["spine"]) - n)   # a standing frame with `seconds` of clip after it, if the clip has them
    f = standing_frame({b: v[:head] for b, v in pos.items()})
    hold = int(calibration * rt.FPS)
    frames = [f] * hold + list(range(f, min(f + int(seconds * rt.FPS), len(pos["spine"]))))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for k, i in enumerate(frames):
            bones = {b: dict(zip("xyz", (pos[b][i] / 100.0).round(5).tolist())) for b in rt.BONES}  # cm -> m
            fh.write(json.dumps({"t": round(k / rt.FPS, 4), "actor": Path(bvh).stem, "bones": bones}) + "\n")
    return len(frames) / rt.FPS, f / rt.FPS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="a .bvh file or a folder of them")
    ap.add_argument("--out", default=str(rt.REPO / "training" / "motions" / "lafan1_csv"))
    ap.add_argument("--skip", default="obstacles,ground,fallAndGetUp,pushAndFall,sprint,crawl",
                    help="comma-separated clip name prefixes to leave out")
    ap.add_argument("--take", help="instead: write one .bvh as a suit take (.jsonl) to this path, for "
                                   "lindy_follow.py take")
    ap.add_argument("--seconds", type=float, default=30.0, help="with --take: how much of the clip")
    args = ap.parse_args(argv)
    if args.take:
        total, start = write_take(args.src, args.take, args.seconds)
        print("%s: %.1f s take (1 s standing still, then the clip from %.1f s)" % (args.take, total, start))
        return 0
    src = Path(args.src)
    files = sorted(src.rglob("*.bvh")) if src.is_dir() else [src]
    skip = tuple(s for s in args.skip.split(",") if s)
    files = [f for f in files if not f.stem.startswith(skip)]
    robot = rt.T1()
    kept_all = 0
    for f in files:
        kept, total, scale, ref_t = convert(f, args.out, robot)
        kept_all += kept
        print("%-32s %2d of %2d pieces kept (human x%.2f, standing reference at %.1f s)"
              % (f.stem, kept, total, scale, ref_t), flush=True)
    print("%d pieces of up to %.0f s in %s\nNext:  python training/lindy_mj_train.py motion %s --library lafan1"
          % (kept_all, CHUNK_SECONDS, args.out, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

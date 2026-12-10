"""Your own Rokoko suit takes -> training data and exams, in one command (see training/RECORD_SUIT_TAKES.md).

    python training/suit_takes.py prepare takes/mike                 # every .jsonl in it; takes named test_* are held out
    python training/lindy_gpu_train.py train lafan1_mike --resume --start-from <checkpoint> --focus mike

`prepare` does, for every take (rokoko_to_t1.py record's .jsonl):
1. Splits it where the stream dropped out (no frames for MAX_GAP s) and resamples each part to 50 fps.
2. Finds bad frames in the human data: missing or non-finite numbers, bones that teleport (BONE_SPEED, PELVIS_SPEED),
   limbs that change length (BONE_STRETCH: Studio's solver glitching) or spin impossibly fast (LIMB_SPIN). Bad
   frames and BAD_MARGIN s around them are cut out; parts shorter than bvh_to_t1.MIN_CHUNK_SECONDS are dropped.
3. Retargets each clean part with rokoko_to_t1's retargeter (with the arm-flip fix: an arm just past the
   shoulder-roll limit is clamped, not turned round), from its most standing-straight frame, like LAFAN1.
4. Cuts 10 s pieces, puts them on the floor and keeps those the T1 could plausibly do (bvh_to_t1.chunk_ok),
   then drops pieces with a turned-round shoulder (arm_flipped) or joints stuck at the retargeter's speed cap
   (the human moved faster than the T1 can, or the data jumped).
5. Training takes -> motions/<who>/ (npz); held-out takes -> motions/<who>_heldout/ (npz, for exam2) and their
   raw stream up to the first bad frame -> motions/takes_<who>/ (for the live exam, which needs the standing
   start). Then motions/<base>_<who>/ = the base library (LAFAN1) + yours, as hard links (no extra disk).
A report goes to motions/<who>_report.txt.

Exams on your held-out takes:
    python training/lindy_follow.py live  <policy> training/motions/takes_mike/*.jsonl [--hard]
    python training/lindy_follow.py exam2 <policy> training/motions/mike_heldout/*.npz
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bvh_to_t1 as bt  # noqa: E402
import rokoko_to_t1 as rt  # noqa: E402
from rokoko_to_t1 import t1_arms  # noqa: E402

TRAINING = rt.REPO / "training"
SIM_VENV = rt.REPO / "external" / "sim-venv"
HELDOUT_PREFIX = "test"

MAX_GAP = rt.MAX_GAP     # s without frames: the take is split there
BONE_SPEED = 15.0        # m/s: faster than any human hand (a fast punch is ~10)
PELVIS_SPEED = 6.0       # m/s: faster than a sprint
BONE_STRETCH = 0.15      # a limb more than 15% longer or shorter than its median in the take
LIMB_SPIN = 40.0         # rad/s a limb's direction turns (a fast punch's forearm is ~20)
BAD_MARGIN = 0.2         # s cut out on each side of a bad frame
STAND_SECONDS = 1.0      # a held-out take must start with this much standing still (live calibration)
STAND_SPEED = 0.15       # m/s: the fastest any bone may move during it
FLIP_PITCH = 2.0         # rad: |shoulder pitch| above this with the upper arm pointing down = turned round
SPEED_CAP_RUN = 50       # frames (1 s) in a row with a joint at the retargeter's speed cap = stuck swinging round

LIMBS = [(s + a, s + b) for s in ("left", "right") for a, b in
         (("UpperArm", "LowerArm"), ("LowerArm", "Hand"), ("UpLeg", "Leg"), ("Leg", "Foot"))]


# ---------------------------------------------------------------------------------------- human side

def load_raw(path):
    """Receive times (N,) and bone positions {bone: (N, 3)}, metres, Rokoko axes. Unlike rt.load_take it keeps
    gaps (they are split here) and missing bones / bad numbers become NaN (they are bad frames here)."""
    t, pos = [], {b: [] for b in rt.BONES}
    with open(path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                t.append(row["t"])
                for b in rt.BONES:
                    p = row["bones"].get(b)
                    pos[b].append((p["x"], p["y"], p["z"]) if p else (np.nan,) * 3)
    return np.asarray(t, float), {b: np.asarray(v, float) for b, v in pos.items()}


def split_at_gaps(t):
    """[(start, stop)] index ranges of the take with no gap over MAX_GAP s."""
    cuts = np.flatnonzero(np.diff(t) > MAX_GAP) + 1
    edges = [0, *cuts.tolist(), len(t)]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a >= 2]


def bad_frames(pos, fps=rt.FPS):
    """(N,) bool: frames that can't be real human motion, and a {reason: count} summary."""
    n = len(pos["spine"])
    why = {}

    def mark(name, mask):
        if mask.any():
            why[name] = int(mask.sum())
        return mask

    bad = mark("missing", ~np.all([np.isfinite(v).all(1) for v in pos.values()], axis=0))
    clean = {b: np.where(np.isfinite(v), v, 0.0) for b, v in pos.items()}
    speed = lambda v: np.r_[0.0, np.linalg.norm(np.diff(v, axis=0), axis=1) * fps]  # noqa: E731
    bad |= mark("teleport", np.max([speed(v) for v in clean.values()], axis=0) > BONE_SPEED)
    pelvis = (clean["leftUpLeg"] + clean["rightUpLeg"]) / 2
    bad |= mark("pelvis jump", speed(pelvis) > PELVIS_SPEED)
    for a, b in LIMBS:
        seg = clean[b] - clean[a]
        length = np.linalg.norm(seg, axis=1)
        med = np.median(length[~bad]) if (~bad).any() else np.median(length)
        bad |= mark("stretch", np.abs(length / max(med, 1e-6) - 1.0) > BONE_STRETCH)
        d = seg / np.maximum(length, 1e-6)[:, None]
        spin = np.r_[0.0, np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1)) * fps]
        bad |= mark("spin", spin > LIMB_SPIN)
    return bad if n else np.zeros(0, bool), why


def clean_parts(bad, min_frames, margin=int(BAD_MARGIN * rt.FPS)):
    """[(start, stop)] runs of good frames, with `margin` frames trimmed next to every bad one."""
    grown = bad.copy()
    for k in np.flatnonzero(bad):
        grown[max(0, k - margin):k + margin + 1] = True
    parts, start = [], None
    for i, b in enumerate(np.r_[grown, True]):
        if not b and start is None:
            start = i
        elif b and start is not None:
            if i - start >= min_frames:
                parts.append((start, i))
            start = None
    return parts


def starts_standing(pos, fps=rt.FPS):
    """Whether the take starts with STAND_SECONDS of standing still (what the live retargeter calibrates on)."""
    k = int(STAND_SECONDS * fps)
    if len(pos["spine"]) < k + 1:
        return False
    fastest = max(np.linalg.norm(np.diff(v[:k + 1], axis=0), axis=1).max() for v in pos.values()) * fps
    return bool(fastest < STAND_SPEED)


# ---------------------------------------------------------------------------------------- robot side

def arm_flipped(rows):
    """(N,) bool: frames where a shoulder is turned round (pitch near +-pi while the upper arm points down),
    the retarget bug that made a third of the AMASS clips worse. The fix should leave none."""
    out = np.zeros(len(rows), bool)
    for side, sl in rt.ARMS.items():
        q = rows[:, 7:][:, sl]
        for i in np.flatnonzero(np.abs(q[:, 0]) > FLIP_PITCH):
            u, _ = t1_arms.arm_directions(side, tuple(q[i]))
            out[i] |= u[2] < -0.3
    return out


def at_speed_cap(rows):
    """Longest run of frames where some joint moves at the retargeter's speed cap."""
    v = np.abs(np.diff(rows[:, 7:], axis=0)).max(1) * rt.FPS
    capped = v >= 0.95 * rt.MAX_JOINT_SPEED
    longest = run = 0
    for c in capped:
        run = run + 1 if c else 0
        longest = max(longest, run)
    return longest


def pieces(pos, robot, name):
    """Clean human frames at 50 fps -> [(piece name, CSV rows)] kept, and [(piece name, why)] dropped."""
    rows, _ = rt.retarget(pos, robot, ref=bt.standing_frame(pos))
    n = int(bt.CHUNK_SECONDS * rt.FPS)
    kept, dropped = [], []
    for k, start in enumerate(range(0, len(rows), n)):
        piece = rows[start:start + n]
        pname = "%s_%03d" % (name, k)
        if len(piece) < bt.MIN_CHUNK_SECONDS * rt.FPS:
            continue
        piece, soles = bt.put_on_floor(piece, robot)
        ok, why = bt.chunk_ok(piece, soles)
        if ok and arm_flipped(piece).any():
            ok, why = False, "shoulder turned round in %d frames" % arm_flipped(piece).sum()
        if ok and at_speed_cap(piece) >= SPEED_CAP_RUN:
            ok, why = False, "joints at the speed cap for %d frames" % at_speed_cap(piece)
        (kept.append((pname, piece)) if ok else dropped.append((pname, why)))
    return kept, dropped


def write_live_take(path, out, stop):
    """The raw take's first `stop` frames (up to the first bad one) as a take for the live exam."""
    with open(path) as f, open(out, "w") as g:
        for k, line in enumerate(x for x in f if x.strip()):
            if k >= stop:
                break
            g.write(line)


def prepare_take(path, robot, who):
    """One take -> ([(piece name, rows)], report lines, raw frames usable for the live exam from the start)."""
    t, raw = load_raw(path)
    name = "%s_%s" % (who, Path(path).stem)
    lines, kept = [], []
    live_frames = 0
    gaps = split_at_gaps(t)
    if len(gaps) > 1:
        lines.append("  stream dropped out %d times" % (len(gaps) - 1))
    for g, (a, b) in enumerate(gaps):
        tg, rg = t[a:b], {k: v[a:b] for k, v in raw.items()}
        bad_raw, why = bad_frames(rg, fps=1.0 / np.median(np.diff(tg)))
        if g == 0:
            first_bad = np.flatnonzero(bad_raw)
            live_frames = int(first_bad[0]) if len(first_bad) else b - a
        good = ~bad_raw
        if good.sum() < 2:
            lines.append("  part %d: no good frames" % g)
            continue
        # 50 fps from the good frames only; a 50 fps frame is bad if a bad raw frame is next to it
        pos = rt.resample(tg[good], {k: v[good] for k, v in rg.items()})
        ts = tg[good][0] + np.arange(len(pos["spine"])) / rt.FPS
        bad = np.interp(ts, tg, bad_raw.astype(float)) > 0
        if why:
            lines.append("  part %d: bad frames (%s), %.1f s cut" % (
                g, ", ".join("%s %d" % kv for kv in why.items()), bad.sum() / rt.FPS))
        for c, (s, e) in enumerate(clean_parts(bad, int(bt.MIN_CHUNK_SECONDS * rt.FPS))):
            k_kept, k_dropped = pieces({k: v[s:e] for k, v in pos.items()}, robot, "%s_%d%d" % (name, g, c))
            kept += k_kept
            lines += ["  %s dropped: %s" % d for d in k_dropped]
    return kept, lines, live_frames


# ---------------------------------------------------------------------------------------- folders

def link_library(base, extra, out):
    """out/ = every .npz of base/ and extra/, as hard links (same disk, no copies)."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for src in (base, extra):
        for f in sorted(src.glob("*.npz")):
            os.link(f, out / f.name)
    return len(list(out.glob("*.npz")))


def to_library(csv_dir, library):
    """CSVs -> motions/<library>/*.npz with lindy_mj_train.py motion (it runs in the sim venv)."""
    shutil.rmtree(rt.MOTIONS / library, ignore_errors=True)
    if any(csv_dir.glob("*.csv")):
        subprocess.check_call([sys.executable, str(TRAINING / "lindy_mj_train.py"), "motion", str(csv_dir),
                               "--library", library])


def prepare(takes_dir, who, base, heldout):
    takes = sorted(Path(takes_dir).glob("*.jsonl"))
    if not takes:
        raise SystemExit("no .jsonl takes in %s" % takes_dir)
    held = [p for p in takes if p.stem.startswith(heldout)]
    if not held or len(held) == len(takes):
        raise SystemExit("need some takes named %s* (held out for the exams) and some not: %d of %d are"
                         % (heldout, len(held), len(takes)))
    base_dir = rt.MOTIONS / base
    if not any(base_dir.glob("*.npz")):
        raise SystemExit("no base library %s (make LAFAN1's first, see training/README.md)" % base_dir)
    out = {"train": rt.MOTIONS / (who + "_csv"), "heldout": rt.MOTIONS / (who + "_heldout_csv"),
           "live": rt.MOTIONS / ("takes_" + who)}
    for d in out.values():
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    robot = rt.T1()
    report, seconds = [], {"train": 0.0, "heldout": 0.0}
    for p in takes:
        kind = "heldout" if p in held else "train"
        kept, lines, live_frames = prepare_take(p, robot, who)
        for pname, rows in kept:
            rt.write_csv(rows, out[kind] / (pname + ".csv"))
            seconds[kind] += len(rows) / rt.FPS
        head = "%-28s %-8s %d pieces, %.0f s" % (p.name, kind, len(kept), sum(len(r) for _, r in kept) / rt.FPS)
        if kind == "heldout":
            t, raw = load_raw(p)
            fps = 1.0 / np.median(np.diff(t))
            stand = starts_standing(rt.resample(t[:live_frames], {k: v[:live_frames] for k, v in raw.items()}))
            if live_frames / fps >= 5.0 and stand:
                write_live_take(p, out["live"] / p.name, live_frames)
                head += "; live exam: %.0f s" % (live_frames / fps)
            else:
                head += "; NOT in the live exam (%s)" % ("no standing start" if not stand else "under 5 s clean")
        report += [head] + lines
        print("\n".join([head] + lines), flush=True)
    to_library(out["train"], who)
    to_library(out["heldout"], who + "_heldout")
    mixed = "%s_%s" % (base, who)
    n = link_library(base_dir, rt.MOTIONS / who, rt.MOTIONS / mixed)
    report.append("training: %.1f min of yours; held out: %.1f min; library %s: %d clips"
                  % (seconds["train"] / 60, seconds["heldout"] / 60, mixed, n))
    (rt.MOTIONS / (who + "_report.txt")).write_text("\n".join(report) + "\n")
    print(report[-1])
    print("Train:  python training/lindy_gpu_train.py train %s --resume --start-from <checkpoint> --focus %s"
          % (mixed, who))
    print("Exams:  python training/lindy_follow.py live <policy> training/motions/takes_%s/*.jsonl\n"
          "        python training/lindy_follow.py exam2 <policy> training/motions/%s_heldout/*.npz" % (who, who))


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="a folder of takes -> training library + held-out exams")
    p.add_argument("takes", help="folder of .jsonl takes (rokoko_to_t1.py record)")
    p.add_argument("--who", default="mike", help="name prefix for the pieces (and --focus when training)")
    p.add_argument("--base", default="lafan1", help="library to add them to (training/motions/<base>/)")
    p.add_argument("--heldout", default=HELDOUT_PREFIX, help="takes whose names start with this are held out")
    args = ap.parse_args(raw)
    if Path(sys.prefix).resolve() != SIM_VENV.resolve():
        py = rt.REPO / "external" / "sim-venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not py.exists():
            raise SystemExit("Set up first:  python training/setup_env.py sim")
        return subprocess.call([str(py), str(Path(__file__).resolve()), *raw])
    prepare(args.takes, args.who, args.base, args.heldout)
    return 0


if __name__ == "__main__":
    sys.exit(main())

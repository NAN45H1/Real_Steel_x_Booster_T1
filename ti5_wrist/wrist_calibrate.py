"""Guided calibration of Lindy's custom wrists on the gantry: one Ti5 module at a time, small steps, the operator
confirms every move. Finds each joint's direction, zero and limits (and, if asked, how fast it follows a step),
writes them into wrist_config.json as it goes, and `apply` puts them into the sim model.

    python ti5_wrist/wrist_calibrate.py --bus fake calibrate left_wrist_lower     # rehearse on a fake module
    python ti5_wrist/wrist_calibrate.py --bus canalystii --channel 0 calibrate left_wrist_lower
    python ti5_wrist/wrist_calibrate.py --bus canalystii --channel 0 calibrate right_wrist_lower --can-id 3
    python ti5_wrist/wrist_calibrate.py measure          # calipers and ruler: lengths and hand size (no motors)
    python ti5_wrist/wrist_calibrate.py apply            # show what changes in the sim model
    python ti5_wrist/wrist_calibrate.py apply --write    # write it (lindy_arm_model.ARM, mj_env27.WRIST_KP/KD)

What `calibrate <joint>` does (only that module is driven; README.md's safety defaults stay on):
  1. status (nothing moves): model, ratio, errors, voltage, temperatures. A different ratio goes into the config.
  2. hold 3 s where it is: it must not move.
  3. direction: +3 degrees, you say which way it went. The driver's sign is set so + matches the sim model
     (roll: counter-clockwise seen from the hand looking back at the elbow; pitch: hand bends toward the palm).
  4. zero: you type degrees (at most 3 per entry) until the wrist is at the sim model's zero pose, then `z`.
  5. limits: from zero, Enter = one 3-degree step towards the end; `s` when about 1 cm from a printed part or a
     cable is tight. If it pushes on something first (lags its target or draws current), the tool backs off and
     records that. Same the other way. Soft limits keep a margin inside the stops.
  6. step test (optional): 0.2 rad step and back, recorded at 100 Hz, fitted with a spring-damper model.
  It never moves more than one step past where the joint has already been, never more than 3 degrees per entry,
  never more than half a turn from where it started. `x` at any prompt, Ctrl+C or any error disables the module.

The sim model's conventions (training/lindy_arm_model.py): ti5 `<side>_wrist_lower` (big CRA-RI40-52) is
`<side>_wrist_roll_joint`, ti5 `<side>_wrist_upper` (small CRA-RI30-40) is `<side>_wrist_pitch_joint`. Once the sign
and zero are set here, the driver's joint angle IS the sim joint angle, so the limits go into the model unchanged.
"""
import argparse
import datetime
import json
import math
import queue
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import ti5_wrist as t  # noqa: E402

RESULTS = HERE / "calibration"
STEP = math.radians(3.0)    # rad, the largest move one entry can make
REACH = math.pi             # rad, the farthest the tool ever goes from where the joint started
CALIB_SPEED = 0.5           # rad/s cap while exploring
CALIB_CURRENT = 0.35        # fraction of the module's absolute max current, cap while exploring
CONTACT_LAG = 0.03          # rad behind its target after settling = pushing on something
CONTACT_CURRENT = 0.4       # share of the current limit above the free-hanging hold current = pushing on something
MARGIN_SEEN = 0.05          # rad kept inside a stop the operator called (already ~1 cm short of touching)
MARGIN_CONTACT = 0.10       # rad kept inside a stop found by touching
STEP_TEST = 0.2             # rad
STEP_TEST_SPEED = 2.0       # rad/s for the step test only
MEASURED_LENGTHS = ("tube_start", "roll_to_pitch", "pitch_to_mount", "hand_palm", "hand_finger", "hand_width",
                    "hand_thickness")
LENGTH_PROMPTS = {
    "tube_start": "A1 elbow bend axis (centre of the black elbow motor) -> start of the white tube, along the forearm",
    "roll_to_pitch": "A2 tube end (big motor's output face) -> centre of the small motor",
    "pitch_to_mount": "A3 centre of the small motor -> the hand's mounting face",
    "hand_palm": "A4a hand: mounting face -> knuckles",
    "hand_finger": "A4b hand: knuckles -> middle fingertip, fingers straight",
    "hand_width": "A5a hand: width across the knuckles",
    "hand_thickness": "A5b hand: palm thickness",
}


def sim_joint(name):
    """ti5 joint name -> (sim joint name, 'roll' or 'pitch')."""
    m = re.fullmatch(r"(left|right)_wrist_(upper|lower)", name)
    if not m:
        raise SystemExit("joint names are <left|right>_wrist_<upper|lower>, got %r" % name)
    kind = "pitch" if m.group(2) == "upper" else "roll"
    return "%s_wrist_%s_joint" % (m.group(1), kind), kind


DIRECTION_Q = {
    "roll": ("Look from the hand back toward the elbow. Did the hand turn counter-clockwise (c) or clockwise (w)? "
             "(n = it did not move)", "c"),
    "pitch": ("Did the hand bend toward the palm (p) or toward the back of the hand (b)? (n = it did not move)", "p"),
}
ZERO_POSE = {
    "roll": "arm hanging straight down: the palm faces the way the elbow bends (forward), fingers pointing down",
    "pitch": "the hand straight in line with the forearm, not bent toward the palm or the back",
}


class Abort(RuntimeError):
    pass


# ---------------------------------------------------------------- the person at the keyboard

class Console:
    """Reads stdin on a thread, so the wizard keeps the wrist held (and checked) while you think."""

    def __init__(self):
        self.lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in sys.stdin:
            self.lines.put(line.strip())
        self.lines.put("x")       # stdin closed: abort

    def say(self, text, key=None):
        print(text, flush=True)

    def answer(self, timeout):
        try:
            return self.lines.get(timeout=timeout)
        except queue.Empty:
            return None


# ---------------------------------------------------------------- the wizard

class Calibration:
    """Calibrates one joint. `w` is a ti5_wrist.Wrists holding only that joint."""

    def __init__(self, w, op, cfg_path, cfg, log=print):
        self.w, self.op, self.cfg_path, self.cfg, self.log = w, op, cfg_path, cfg, log
        self.j = w.joints[0]
        self.entry = cfg["joints"][self.j.name]
        self.sim_name, self.kind = sim_joint(self.j.name)
        self.report = {"joint": self.j.name, "sim_joint": self.sim_name, "can_id": self.j.id,
                       "date": datetime.datetime.now().isoformat(timespec="seconds")}
        self.raw_seen = None      # (lo, hi) module angles (rad) the joint has been at
        self.raw_start = None

    # -------------------------------------------- talking
    def ask(self, text, key, valid=None):
        """Ask and keep holding the joint until an answer comes. `x` aborts."""
        self.op.say(text, key)
        while True:
            a = self.op.answer(0.02)
            if a is None:
                if self.w.enabled:
                    self.w.step({}, 0.02)
                continue
            if a.lower() == "x":
                raise Abort("stopped by the operator")
            if valid is None or valid(a):
                return a
            self.op.say("  ? not understood: %r" % a, key)

    def yes(self, text, key):
        return self.ask(text + " (y/n)", key, lambda a: a.lower() in ("y", "n")).lower() == "y"

    # -------------------------------------------- module angles and the safe window
    def raw(self):
        """The module's output angle (rad), before sign and zero."""
        return self.w.ask(self.j, t.GET_POSITION) / t.COUNTS_PER_TURN * 2 * math.pi

    def to_joint(self, raw):
        return (raw - self.j.zero) * self.j.sign

    def to_raw(self, q):
        return self.j.zero + self.j.sign * q

    def _window(self, extra_raw=None):
        """Joint and module limits = the range already visited (plus one new target), in the current frame."""
        lo, hi = self.raw_seen
        if extra_raw is not None:
            lo, hi = min(lo, extra_raw), max(hi, extra_raw)
            self.raw_seen = (lo, hi)
        a, b = sorted((self.to_joint(lo), self.to_joint(hi)))
        self._limits(a - 1e-3, b + 1e-3)

    def _limits(self, lo, hi):
        """The driver's soft limits and the module's own position limits."""
        self.j.lo, self.j.hi = lo, hi
        c_lo, c_hi = sorted((self.j.to_counts(lo), self.j.to_counts(hi)))
        self.w.tell(self.j, t.SET_MAX_POS, c_hi)
        self.w.tell(self.j, t.SET_MIN_POS, c_lo)

    def set_frame(self, sign, zero):
        """Change the driver's sign/zero in place, holding the joint exactly where it is."""
        raw = self.raw()
        self.j.sign, self.j.zero = sign, zero
        self.w.q[self.j.name] = self.w.cmd[self.j.name] = self.to_joint(raw)
        self._window()

    def _speed_limit(self, rad_s):
        self.j.max_speed = rad_s
        v = int(rad_s / (2 * math.pi) * self.j.ratio / t.SPEED_UNIT_HZ)
        self.w.tell(self.j, t.SET_MAX_SPEED, v)
        self.w.tell(self.j, t.SET_MIN_SPEED, -v)

    def settle(self, seconds=0.3):
        """Hold, then -> (mean current mA, lag behind the target rad)."""
        cur, end = [], time.monotonic() + seconds
        while time.monotonic() < end:
            c, _, q = self.w.step({}, 0.01)[self.j.name]
            cur.append(c)
            time.sleep(0.01)
        return float(np.mean(cur[len(cur) // 2:])), abs(self.w.q[self.j.name] - self.w.cmd[self.j.name])

    def go(self, q):
        """Move to joint angle q inside the visited window (no new ground)."""
        self.w.move_to({self.j.name: q}, settle=0.2)

    def jog(self, delta):
        """One step of new ground: at most STEP, at most REACH from the start. -> True if it pushed on something."""
        if abs(delta) > STEP + 1e-9:
            raise Abort("a jog of %.3f rad is over the %.2f rad step" % (delta, STEP))
        target = self.w.cmd[self.j.name] + delta
        target_raw = self.to_raw(target)
        if abs(target_raw - self.raw_start) > REACH:
            raise Abort("that would be more than half a turn from where the joint started")
        self._window(target_raw)
        self.w.move_to({self.j.name: target}, settle=0.1)
        cur, lag = self.settle()
        return lag > CONTACT_LAG or abs(cur - self.hold_current) > CONTACT_CURRENT * self.current_limit

    # -------------------------------------------- the steps
    def run(self):
        j = self.j
        self.log("\n== %s (CAN id %d) = sim %s ==" % (j.name, j.id, self.sim_name))
        if not self.yes("Lindy hangs in the gantry in Damping, no policy running, only this wrist module powered, the "
                        "arm free to move, someone on the e-stop and hands clear of the fingers. Ready?", "ready"):
            raise Abort("not ready")
        self.status()
        self.start_and_hold()
        self.direction()
        self.zero()
        self.limits()
        if self.yes("Step test: 0.2 rad step and back at up to %.0f rad/s, recorded to fit the sim's gains. Run it?"
                    % STEP_TEST_SPEED, "step_test"):
            self.step_test()
        self.go(0.0)
        self.save_report()
        self.log("done: %s sign %+d, zero %.4f rad (module), soft limits [%.3f, %.3f] rad"
                 % (j.name, self.entry["sign"], self.entry["zero_rad"], *self.entry["soft_limits_rad"]))
        return self.report

    def status(self):
        st = self.w.status(self.j)
        self.log("status: " + json.dumps(st))
        if st["errors"] != "none":
            raise Abort("module reports errors: " + st["errors"])
        self.report["status"] = st
        if st["ratio"] is not None and st["ratio"] != self.j.ratio:
            self.log("module says gear ratio %d (config had %d): using it" % (st["ratio"], self.j.ratio))
            self.j.ratio = self.entry["ratio"] = st["ratio"]
            self.save_config()

    def start_and_hold(self):
        j = self.j
        self.raw_start = self.raw()
        self.raw_seen = (self.raw_start, self.raw_start)
        j.lo, j.hi = self.to_joint(self.raw_start) - 1e-3, self.to_joint(self.raw_start) + 1e-3
        j.max_speed = min(j.max_speed, CALIB_SPEED)
        j.current_fraction = min(j.current_fraction, CALIB_CURRENT)
        self.w.start()
        self.current_limit = self.w.ask(j, t.GET_ABS_MAX_CURRENT) * j.current_fraction
        q0 = self.w.q[j.name]
        self.log("holding 3 s where it is...")
        self.hold_current, _ = self.settle(3.0)
        drift = abs(self.w.q[j.name] - q0)
        self.report["hold"] = {"drift_rad": round(drift, 5), "current_ma": round(self.hold_current, 1)}
        if drift > 0.01:
            raise Abort("the joint moved %.3f rad while holding still: encoder or direction problem" % drift)
        self.log("held still (moved %.4f rad), current %.0f mA" % (drift, self.hold_current))

    def direction(self):
        q_text, plus = DIRECTION_Q[self.kind]
        self.ask("Next: +3 degrees. Watch the hand. Enter to move.", "before_jog")
        self.jog(STEP)
        a = self.ask(q_text, "direction", lambda a: len(a) == 1 and a.lower() in "cwpbn").lower()
        if a == "n":
            raise Abort("the driver says it moved but nobody saw it: check which module is on this CAN id")
        deg = self.ask("About how many degrees did it move? (Enter = about 3)", "degrees",
                       lambda a: a == "" or _is_number(a))
        seen = 3.0 if deg == "" else abs(float(deg))
        if not 1.5 <= seen <= 6.0:
            raise Abort("commanded 3 deg, saw %.1f deg: the counts-per-turn scale is wrong for this firmware" % seen)
        sign = self.j.sign * (1.0 if a == plus else -1.0)
        self.go(self.to_joint(self.raw_start))        # back to where it started (still the old frame)
        self.set_frame(sign, self.j.zero)
        self.entry["sign"] = sign
        self.report["direction"] = {"answer": a, "degrees_seen": seen, "sign": sign}
        self.save_config()
        self.log("sign = %+d (+ now matches the sim model)" % sign)

    def zero(self):
        self.op.say("Zero pose: %s.\nType degrees to move (at most 3 per entry, e.g. 3 or -1.5); z when it is there."
                    % ZERO_POSE[self.kind], "zero_intro")
        while True:
            a = self.ask("  at %.1f deg from the start. degrees or z:" % math.degrees(self.w.q[self.j.name]
                                                                             - self.to_joint(self.raw_start)),
                         "zero", lambda a: a.lower() == "z" or _is_number(a))
            if a.lower() == "z":
                break
            d = math.radians(float(a))
            if abs(d) > STEP + 1e-9:
                self.op.say("  at most 3 degrees per entry", "zero")
                continue
            if self.jog(d):
                self.op.say("  it pushed on something: moving back", "zero")
                self.go(self.w.cmd[self.j.name] - d)
        zero = self.raw()
        self.set_frame(self.j.sign, zero)
        self.entry["zero_rad"] = round(zero, 5)
        self.report["zero_rad"] = round(zero, 5)
        self.save_config()
        self.log("zero = %.5f rad (module angle)" % zero)

    def limits(self):
        stops, how = {}, {}
        for side, d in (("max", 1.0), ("min", -1.0)):
            self.op.say("Limit, %s side: Enter = one 3-degree step that way, f = a 0.6-degree step, s = stop here "
                        "(about 1 cm before a printed part touches or a cable pulls tight)." % side, "limit_intro")
            while True:
                a = self.ask("  at %+.1f deg. Enter / f / s:" % math.degrees(self.w.q[self.j.name]),
                             "limit_" + side, lambda a: a.lower() in ("", "f", "s"))
                if a.lower() == "s":
                    stops[side], how[side] = self.w.q[self.j.name], "seen"
                    break
                if self.jog(d * (STEP if a == "" else STEP / 5)):
                    stops[side], how[side] = self.w.q[self.j.name], "contact"
                    self.op.say("  it pushed on something at %+.1f deg: recorded, backing off"
                                % math.degrees(stops[side]), "limit_" + side)
                    break
            self.go(0.0)
        margin = {k: MARGIN_SEEN if v == "seen" else MARGIN_CONTACT for k, v in how.items()}
        lo, hi = stops["min"] + margin["min"], stops["max"] - margin["max"]
        if not lo < 0.0 < hi:
            raise Abort("limits [%.3f, %.3f] don't contain the zero pose: zero or limits are wrong" % (lo, hi))
        self.entry["soft_limits_rad"] = [round(lo, 4), round(hi, 4)]
        self.entry["stops_measured_rad"] = {"min": round(stops["min"], 4), "max": round(stops["max"], 4)}
        self.entry["limits_measured"] = True
        self.report["limits"] = {"stops_rad": self.entry["stops_measured_rad"], "found_by": how,
                                 "soft_limits_rad": self.entry["soft_limits_rad"]}
        self.save_config()
        self.log("stops %.3f .. %.3f rad -> soft limits %s" % (stops["min"], stops["max"], self.entry["soft_limits_rad"]))

    def step_test(self):
        j = self.j
        size = min(STEP_TEST, 0.5 * self.entry["soft_limits_rad"][1])
        rows = []
        self._limits(*self.entry["soft_limits_rad"])    # from here on: only inside the measured limits
        self._speed_limit(STEP_TEST_SPEED)
        try:
            t0 = time.monotonic()
            for k, target in enumerate((size, 0.0)):
                for i in range(150):                    # 1.5 s at 100 Hz each way
                    c, _, q = self.w.step({j.name: target}, 0.01)[j.name]
                    rows.append((time.monotonic() - t0, self.w.cmd[j.name], q, c))
                    time.sleep(max(0.0, t0 + (k * 150 + i + 1) * 0.01 - time.monotonic()))
        finally:
            self._speed_limit(CALIB_SPEED)
        a = np.array(rows)
        RESULTS.mkdir(exist_ok=True)
        csv = RESULTS / (j.name + "_step.csv")
        np.savetxt(csv, a, delimiter=",", header="t_s,command_rad,angle_rad,current_ma", comments="", fmt="%.6f")
        omega, zeta, rms = fit_second_order(a[:, 0], a[:, 1], a[:, 2])
        self.report["step_test"] = {"size_rad": size, "csv": csv.name, "omega_rad_s": round(omega, 2),
                                    "zeta": round(zeta, 3), "rms_rad": round(rms, 5),
                                    "rise_90_s": rise_time(a[:, 0], a[:, 2], size), "samples": len(rows)}
        self.log("step test: omega %.1f rad/s, damping ratio %.2f (fit error %.4f rad) -> %s"
                 % (omega, zeta, rms, csv))

    # -------------------------------------------- files
    def save_config(self):
        t.save_config(self.cfg, self.cfg_path)

    def save_report(self):
        RESULTS.mkdir(exist_ok=True)
        self.report["config"] = self.entry
        (RESULTS / (self.j.name + ".json")).write_text(json.dumps(self.report, indent=2) + "\n")


def _is_number(a):
    try:
        float(a)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------- step response fit

def simulate(t_s, cmd, q0, omega, zeta):
    """q'' = omega^2 (cmd - q) - 2 zeta omega q', zero-order-hold cmd, 1 ms substeps."""
    q, v, out = q0, 0.0, np.empty(len(t_s))
    out[0] = q0
    for i in range(1, len(t_s)):
        dt = t_s[i] - t_s[i - 1]
        n = max(1, int(math.ceil(dt / 0.001)))
        h = dt / n
        for _ in range(n):
            v += h * (omega * omega * (cmd[i - 1] - q) - 2 * zeta * omega * v)
            q += h * v
        out[i] = q
    return out


def fit_second_order(t_s, cmd, q):
    """Grid search -> (omega rad/s, damping ratio, rms error rad)."""
    best = (None, None, np.inf)
    for omega in np.geomspace(3, 200, 40):
        for zeta in np.linspace(0.2, 3.0, 29):
            e = float(np.sqrt(np.mean((simulate(t_s, cmd, q[0], omega, zeta) - q) ** 2)))
            if e < best[2]:
                best = (float(omega), float(zeta), e)
    return best


def rise_time(t_s, q, size):
    """Seconds until the angle first reaches 90 % of the first step."""
    i = np.argmax(q >= 0.9 * size)
    return round(float(t_s[i] - t_s[0]), 3) if q[i] >= 0.9 * size else None


def pd_gains(omega, zeta, inertia):
    """Spring-damper on a joint of this inertia (kg m^2) -> (kp Nm/rad, kd Nm s/rad)."""
    return inertia * omega ** 2, 2 * zeta * inertia * omega


# ---------------------------------------------------------------- measure (calipers) and apply (sim model)

def measure(op, path):
    out = json.loads(path.read_text()) if path.exists() else {}
    op.say("Arm on the gantry, wrist modules off. Lengths in mm; Enter keeps the model's guess.", "measure")
    am = _arm_model()
    for k in MEASURED_LENGTHS:
        guess = out.get(k, am.ARM[k]) * 1000
        while True:
            op.say("%s [%.1f mm]:" % (LENGTH_PROMPTS[k], guess), "measure_" + k)
            a = None
            while a is None:
                a = op.answer(0.1)
            if a == "" or _is_number(a):
                break
        if a != "":
            out[k] = float(a) / 1000
    RESULTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out


def _arm_model():
    sys.path.insert(0, str(REPO / "training"))
    import lindy_arm_model
    return lindy_arm_model


def sim_values(cfg, reports, lengths):
    """Everything `apply` writes: {ARM key: value} and (kp, kd) or None."""
    arm, ranges = dict(lengths), {"roll": [], "pitch": []}
    for name, e in cfg["joints"].items():
        if e.get("limits_measured"):
            ranges[sim_joint(name)[1]].append(e["soft_limits_rad"])
    roll_ratios = {r["status"]["ratio"] for r in reports if r["sim_joint"].endswith("roll_joint")
                   and r.get("status", {}).get("ratio")}
    if len(roll_ratios) > 1:
        raise SystemExit("the two big wrist motors read different gear ratios %s: check the labels" % roll_ratios)
    if roll_ratios:   # Ti5 datasheet peak torque of the CRA-RI40-52 at each ratio
        arm["roll_torque"] = {51: 8.3, 101: 11.0}[roll_ratios.pop()]
    for kind, rs in ranges.items():
        if rs:   # one range for both arms in the model: the part both arms can reach
            arm[kind + "_range"] = (max(r[0] for r in rs), min(r[1] for r in rs))
    fits = [r["step_test"] for r in reports if "step_test" in r]
    gains = None
    if fits:
        inertia = sim_wrist_inertia()
        kps, kds = zip(*(pd_gains(f["omega_rad_s"], f["zeta"], inertia[r["sim_joint"]])
                         for r in reports if "step_test" in r for f in [r["step_test"]]))
        gains = (float(np.mean(kps)), float(np.mean(kds)))   # mj_env27 has one KP/KD for all four wrists
    return arm, gains


def sim_wrist_inertia():
    """Each wrist joint's inertia (kg m^2, armature included) in the 27-joint model, arms in the default pose."""
    import mujoco
    am = _arm_model()
    if not am.OUT_27.exists():
        raise SystemExit("%s missing: run python training/lindy_arm_model.py first" % am.OUT_27)
    m = mujoco.MjModel.from_xml_path(str(am.OUT_27))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, full, d.qM)
    out = {}
    for s in ("left", "right"):
        for n in (s + "_wrist_roll_joint", s + "_wrist_pitch_joint"):
            i = m.jnt_dofadr[m.joint(n).id]
            out[n] = float(full[i, i])
    return out


def _num(v):
    return "(%s, %s)" % (_num(v[0]), _num(v[1])) if isinstance(v, (tuple, list)) else repr(round(float(v), 4))


def patch_arm(text, values, stamp):
    """lindy_arm_model.py source -> the same with ARM's numbers replaced (and marked MEASURED)."""
    for k, v in values.items():
        pat = re.compile(r'(\n    "%s": )(\([^)]*\)|[^,\n]+)(,)[^\n]*' % re.escape(k))
        if len(pat.findall(text)) != 1:
            raise SystemExit("ARM[%r] not found exactly once in lindy_arm_model.py" % k)
        text = pat.sub(lambda m: "%s%s%s  # MEASURED %s (wrist_calibrate.py)" % (m.group(1), _num(v), m.group(3), stamp),
                       text)
    return text


def patch_gains(text, kp, kd, stamp):
    """mj_env27.py source -> the same with WRIST_KP / WRIST_KD replaced."""
    for name, v, unit in (("WRIST_KP", kp, "Nm/rad"), ("WRIST_KD", kd, "Nm s/rad")):
        pat = re.compile(r"^%s = [^\n]*" % name, re.M)
        if len(pat.findall(text)) != 1:
            raise SystemExit("%s not found exactly once in mj_env27.py" % name)
        text = pat.sub("%s = %s  # %s, FITTED %s from the gantry step test (wrist_calibrate.py)"
                       % (name, _num(round(v, 3)), unit, stamp), text)
    return text


def apply(cfg, write):
    import difflib
    reports = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*_wrist_*.json"))]
    lp = RESULTS / "arm_measurements.json"
    lengths = json.loads(lp.read_text()) if lp.exists() else {}
    arm, gains = sim_values(cfg, reports, lengths)
    stamp = datetime.date.today().isoformat()
    files = [(REPO / "training" / "lindy_arm_model.py", lambda s: patch_arm(s, arm, stamp))]
    if gains:
        files.append((REPO / "training" / "mj_env27.py", lambda s: patch_gains(s, *gains, stamp)))
    if not arm and not gains:
        print("nothing measured yet: run `calibrate <joint>` or `measure` first")
        return 1
    for path, fn in files:
        old = path.read_text()
        new = fn(old)
        sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                   str(path.relative_to(REPO)), str(path.relative_to(REPO))))
        if write:
            path.write_text(new)
    print("\nwritten. Next: python training/lindy_arm_model.py, then python -m unittest "
          "training/test_lindy_arm_model.py training/test_lindy_wrists.py training/test_mj_env27.py"
          if write else "\n(dry run: add --write to change the files)")
    return 0


# ---------------------------------------------------------------- command line

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bus", default="fake", help="fake, or a python-can interface (canalystii, pcan, slcan, ...)")
    ap.add_argument("--channel", default="0")
    ap.add_argument("--bitrate", type=int, default=t.BITRATE)
    ap.add_argument("--config", default=str(t.CONFIG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="guided: direction, zero, limits, step test for ONE joint")
    c.add_argument("joint", help="left_wrist_lower (roll), left_wrist_upper (pitch), right_wrist_...")
    c.add_argument("--can-id", type=int, help="add the joint to the config with this CAN id (new right-arm joints)")
    sub.add_parser("measure", help="calipers and ruler: lengths and hand size into the sim model (no motors)")
    a = sub.add_parser("apply", help="put the results into the sim model (dry run without --write)")
    a.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config)
    cfg = t.load_config(cfg_path)

    if args.cmd == "measure":
        measure(Console(), RESULTS / "arm_measurements.json")
        return 0
    if args.cmd == "apply":
        return apply(cfg, args.write)

    sim_joint(args.joint)
    if args.joint not in cfg["joints"]:
        if args.can_id is None:
            raise SystemExit("%s is not in %s: add --can-id N" % (args.joint, cfg_path))
        template = cfg["joints"][args.joint.replace("right", "left")]
        cfg["joints"][args.joint] = dict(template, can_id=args.can_id, sign=1.0, zero_rad=0.0,
                                         soft_limits_rad=[-0.15, 0.15], limits_measured=False)
        cfg["joints"][args.joint].pop("stops_measured_rad", None)
        t.save_config(cfg, cfg_path)
    one = dict(cfg, joints={args.joint: cfg["joints"][args.joint]})
    bus = t.open_bus(args, one)
    try:
        with t.Wrists(bus, one) as w:
            Calibration(w, Console(), cfg_path, cfg).run()
        return 0
    except (t.EStop, Abort) as e:
        print("STOPPED: %s (module disabled; what was confirmed so far is saved in %s)" % (e, cfg_path))
        return 2
    finally:
        bus.close()


if __name__ == "__main__":
    sys.exit(main())

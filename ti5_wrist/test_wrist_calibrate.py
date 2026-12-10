"""python ti5_wrist/test_wrist_calibrate.py  (or pytest): the calibration wizard against a fake wrist module with
a hidden direction, zero and hard stops, driven by a simulated operator who only says what a person would see."""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ti5_wrist as t  # noqa: E402
import wrist_calibrate as wc  # noqa: E402

REPO = HERE.parent


class StoppedModule(t.FakeModule):
    """A fake module whose output hits printed parts at stop_lo/stop_hi (module angle, rad)."""

    def __init__(self, can_id, stop_lo, stop_hi, **kw):
        super().__init__(can_id, **kw)
        self.stop_lo, self.stop_hi = stop_lo, stop_hi
        self.peak_push = 0.0      # largest current while pressed on a stop

    def physics(self, dt):
        super().physics(dt)
        if not self.stop_lo <= self.pos <= self.stop_hi:
            self.pos, self.vel = min(self.stop_hi, max(self.stop_lo, self.pos)), 0.0
            self.peak_push = max(self.peak_push, abs(self.current))


class Person:
    """Looks at the fake wrist. true_sign/true_zero: how the module sits in the arm (unknown to the wizard)."""

    def __init__(self, module, true_sign, true_zero, calls_stops=True):
        self.m, self.sign, self.zero, self.calls_stops = module, true_sign, true_zero, calls_stops
        self.before = module.pos
        self.said = []

    def angle(self):          # the sim-frame angle a person sees
        return self.sign * (self.m.pos - self.zero)

    def say(self, text, key=None):
        self.said.append(text)
        self.last_key = key

    def answer(self, timeout):
        return self._answer(self.last_key)

    def _answer(self, key):
        if key == "before_jog":
            self.before = self.m.pos
            return ""
        if key == "direction":
            moved = self.sign * (self.m.pos - self.before)
            return ("c" if moved > 0 else "w") if self.kind == "roll" else ("p" if moved > 0 else "b")
        if key == "degrees":
            return "%.1f" % math.degrees(abs(self.m.pos - self.before))
        if key == "zero":
            err = self.angle()
            if abs(err) < 0.004:
                return "z"
            return "%.2f" % max(-3.0, min(3.0, -math.degrees(err)))
        if key in ("limit_max", "limit_min"):
            stop = self.sign * ((self.m.stop_hi if (key == "limit_max") == (self.sign > 0) else self.m.stop_lo)
                                - self.zero)
            near = abs(stop - self.angle()) < 0.08
            return "s" if self.calls_stops and near else ""
        return "y"          # ready, step test


def run(joint, true_sign, true_zero, stops, start, calls_stops=True, step_test=False):
    cfg = t.load_config()
    tmp = Path(tempfile.mkdtemp())
    cfg_path = tmp / "wrist_config.json"
    if joint not in cfg["joints"]:
        cfg["joints"][joint] = dict(cfg["joints"][joint.replace("right", "left")], can_id=3)
    t.save_config(cfg, cfg_path)
    cfg = t.load_config(cfg_path)
    one = dict(cfg, joints={joint: cfg["joints"][joint]})
    m = StoppedModule(int(one["joints"][joint]["can_id"]), *stops, ratio=51)
    m.pos = start
    bus = t.FakeBus([m])
    p = Person(m, true_sign, true_zero, calls_stops)
    p.kind = wc.sim_joint(joint)[1]
    if not step_test:
        orig = p._answer
        p._answer = lambda key: "n" if key == "step_test" else orig(key)
    wc.RESULTS = tmp / "calibration"
    with t.Wrists(bus, one, log=lambda *a: None) as w:
        report = wc.Calibration(w, p, cfg_path, cfg, log=lambda *a: None).run()
    assert m.target is None, "module left enabled"
    return report, t.load_config(cfg_path)["joints"][joint], m, tmp


def test_roll_flipped_offset_zero_operator_calls_stops():
    # module + turns the hand clockwise (sign -1); the sim zero pose is at module angle 0.40;
    # printed parts stop it at module angles -0.6 and 1.5 -> sim angles 1.0 (max) and -1.1 (min)
    report, e, m, _ = run("left_wrist_lower", -1.0, 0.40, (-0.6, 1.5), start=0.30)
    assert e["sign"] == -1.0, e
    assert abs(e["zero_rad"] - 0.40) < 0.006, e
    lo, hi = e["soft_limits_rad"]
    assert e["limits_measured"] is True
    assert -1.1 < lo < -1.1 + 0.08 + wc.MARGIN_SEEN + 0.06, e     # stopped short of the stop, then the margin
    assert 1.0 - 0.08 - wc.MARGIN_SEEN - 0.06 < hi < 1.0, e
    assert report["status"]["ratio"] == 51 and e["ratio"] == 51      # the module's ratio went into the config
    assert m.peak_push == 0.0, "the operator called both stops: it should never have touched"


def test_pitch_touches_stops_and_backs_off():
    report, e, m, _ = run("left_wrist_upper", 1.0, -0.20, (-0.9, 0.5), start=-0.25, calls_stops=False)
    assert e["sign"] == 1.0 and abs(e["zero_rad"] + 0.20) < 0.006, e
    assert report["limits"]["found_by"] == {"max": "contact", "min": "contact"}
    lo, hi = e["soft_limits_rad"]
    assert abs(hi - (0.7 - wc.MARGIN_CONTACT)) < 0.03 and abs(lo - (-0.7 + wc.MARGIN_CONTACT)) < 0.03, e
    limit = m.abs_max_current * wc.CALIB_CURRENT
    assert m.peak_push <= limit + 1, "pushed harder than the calibration current limit"


def test_right_arm_new_joint_and_step_test():
    report, e, m, tmp = run("right_wrist_lower", 1.0, 0.0, (-1.2, 1.2), start=0.0, step_test=True)
    st = report["step_test"]
    assert st["samples"] == 300 and (tmp / "calibration" / "right_wrist_lower_step.csv").exists()
    assert st["rms_rad"] < 0.01, st
    assert json.loads((tmp / "calibration" / "right_wrist_lower.json").read_text())["sim_joint"] == \
        "right_wrist_roll_joint"


def test_abort_disables():
    cfg = t.load_config()
    one = dict(cfg, joints={"left_wrist_upper": cfg["joints"]["left_wrist_upper"]})
    m = t.FakeModule(1)
    bus = t.FakeBus([m])

    class No:
        def say(self, text, key=None):
            pass

        def answer(self, timeout):
            return "x"
    try:
        with t.Wrists(bus, one, log=lambda *a: None) as w:
            wc.Calibration(w, No(), Path(tempfile.mkdtemp()) / "c.json", cfg, log=lambda *a: None).run()
        raise AssertionError("no abort")
    except wc.Abort:
        assert m.target is None


def test_fit_recovers_a_known_spring_damper():
    ts = np.arange(0, 1.5, 0.01)
    cmd = np.where(ts < 0.75, np.minimum(ts * 2.0, 0.2), np.maximum(0.2 - (ts - 0.75) * 2.0, 0.0))
    q = wc.simulate(ts, cmd, 0.0, 30.0, 0.7)
    omega, zeta, rms = wc.fit_second_order(ts, cmd, q)
    assert abs(omega - 30.0) / 30.0 < 0.12 and abs(zeta - 0.7) < 0.12 and rms < 2e-3, (omega, zeta, rms)
    kp, kd = wc.pd_gains(30.0, 0.7, 0.02)
    assert abs(kp - 18.0) < 1e-9 and abs(kd - 0.84) < 1e-9


def test_apply_patches_the_real_sources():
    arm = {"roll_range": (-1.234, 0.987), "tube_start": 0.0475, "roll_torque": 11.0}
    src = (REPO / "training" / "lindy_arm_model.py").read_text()
    new = wc.patch_arm(src, arm, "2026-12-10")
    assert '"roll_range": (-1.234, 0.987),  # MEASURED 2026-12-10' in new
    assert '"tube_start": 0.0475,  # MEASURED' in new
    assert '"roll_torque": 11.0,  # MEASURED' in new
    assert new.count("\n") == src.count("\n") and '"pitch_range": (-1.0, 1.0),   # ESTIMATE' in new
    compile(new, "lindy_arm_model.py", "exec")
    env = (REPO / "training" / "mj_env27.py").read_text()
    new = wc.patch_gains(env, 12.5, 0.75, "2026-12-10")
    assert "WRIST_KP = 12.5  # Nm/rad" in new and "WRIST_KD = 0.75  # Nm s/rad" in new


def test_sim_values_ranges_both_arms():
    cfg = {"joints": {
        "left_wrist_lower": {"limits_measured": True, "soft_limits_rad": [-1.2, 1.4]},
        "right_wrist_lower": {"limits_measured": True, "soft_limits_rad": [-1.4, 1.1]},
        "left_wrist_upper": {"limits_measured": False, "soft_limits_rad": [-0.15, 0.15]}}}
    reports = [{"sim_joint": "left_wrist_roll_joint", "status": {"ratio": 101}}]
    arm, gains = wc.sim_values(cfg, reports, {"hand_palm": 0.11})
    assert arm == {"hand_palm": 0.11, "roll_range": (-1.2, 1.1), "roll_torque": 11.0} and gains is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(name, "ok")

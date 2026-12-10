"""lindy_shake_guard.py and lindy_shake_log.py against Booster's own T1 walking network in MuJoCo.

    external/sim-venv/Scripts/python -m unittest training/test_lindy_shake_guard.py

A soft "hand" (a torque on the trunk) holds Lindy at a lean, as the gantry strap can. The guard must switch a
held, shaking Lindy to Damping, and leave normal walking, a small lean and a short shove alone.
"""
import csv
import importlib
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lindy_shake_guard as sg  # noqa: E402
import lindy_shake_log as sl  # noqa: E402
import lindy_sim2sim as sim  # noqa: E402


def roll_pitch(q):
    w, x, y, z = q
    return (math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))


def run(lean_deg=0.0, axis=1, hold=(0.0, 0.0), vx=0.0, vyaw=0.0, seconds=5.0, use_guard=True):
    """Booster's walking network with a hand holding the trunk at lean_deg (axis 0 roll, 1 pitch) during `hold`
    (start, end s). Returns (time the guard fired or None, rows in lindy_shake_log.py's columns)."""
    import mujoco
    sys.path.insert(0, str(sim.DEPLOY))
    importlib.import_module("tasks.locomotion.robots.t1")
    from booster_deploy.controllers.mujoco_controller import MujocoController
    from booster_deploy.utils.registry import get_task

    class Walker(MujocoController):
        def update_vel_command(self):
            pass

    cfg = get_task("t1_walk")
    cfg.policy.device = "cpu"
    c = Walker(cfg)
    c.vel_command.lin_vel_x, c.vel_command.ang_vel_yaw = vx, vyaw
    m, d = c.mj_model, c.mj_data
    trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
    kp, kd, lim = (c.robot.joint_stiffness.numpy(), c.robot.joint_damping.numpy(), c.robot.effort_limit.numpy())
    g = sg.Guard(m.opt.timestep)
    damping = fired = None
    rows, t = [], 0.0
    c.update_state()
    c.start()
    for _ in range(int(seconds / cfg.policy_dt)):
        c.update_state()
        if c.is_running and damping is None:
            targets = c.policy_step().numpy()
        for _ in range(c.decimation):
            roll, pitch = roll_pitch(d.qpos[3:7])
            if damping is None and c.is_running:
                d.ctrl[:] = np.clip(kp * (targets - d.qpos[7:]) - kd * d.qvel[6:], -lim, lim)
            else:
                d.ctrl[:] = -kd * d.qvel[6:]
            torque = np.zeros(3)
            if hold[0] <= t < hold[1] and damping is None:  # a hand that lets go once Lindy goes limp
                want = math.radians(lean_deg) * min(1.0, (t - hold[0]) / 1.0)
                torque[axis] = 300.0 * (want - (roll, pitch)[axis]) - 30.0 * d.qvel[3 + axis]
            d.xfrc_applied[trunk, 3:] = torque
            mujoco.mj_step(m, d)
            t += m.opt.timestep
            if use_guard and damping is None and g.update(t, roll, pitch, d.qvel[6:]):
                damping = fired = t
            rows.append([t, roll, pitch, 0.0, *d.qvel[3:6], *d.qpos[7:], *d.qvel[6:], *d.qfrc_actuator[6:],
                         *np.zeros(23)])
    return fired, np.array(rows)


def as_log(rows):
    return {n: rows[:, i] for i, n in enumerate(sl.COLUMNS)}


@unittest.skipUnless(sim.DEPLOY.exists(), "needs booster_deploy (setup_env.py sim)")
class WithBoosterWalker(unittest.TestCase):
    def test_held_at_a_lean_it_shakes(self):
        """The problem itself: held at 30 deg, Booster's walker swings its legs for as long as it is held."""
        _, rows = run(30, axis=1, hold=(0.0, 5.0), use_guard=False)
        late = [w for w in sl.windows(as_log(rows)) if w[0] > 1.5]
        self.assertGreaterEqual(sum(1 for w in late if w[2]), len(late) - 1)

    def test_guard_damps_a_held_shaking_lindy(self):
        for axis in (0, 1):
            fired, rows = run(30, axis=axis, hold=(0.0, 5.0))
            self.assertIsNotNone(fired, "axis %d" % axis)
            self.assertLess(fired, 2.5)
            log = as_log(rows)
            i = int(np.searchsorted(log["t"], fired + 0.1))
            j = int(np.searchsorted(log["t"], fired + 0.6))
            legs = [n for n in sl.JOINTS if n[2:5] in ("hip", "kne", "ank")]
            shaking = [n for n in legs if sl.shaking(log["dq_" + n][i:j], 0.002)[0] >= sl.MIN_SHAKE_HZ
                       and sl.shaking(log["dq_" + n][i:j], 0.002)[1] >= sl.MIN_SHAKE_SPEED]
            # held without the guard, 4-7 leg joints shake at once; a limp falling leg may flop one joint
            self.assertLessEqual(len(shaking), 1, "legs still shaking after Damping (axis %d): %s" % (axis, shaking))

    def test_guard_leaves_normal_things_alone(self):
        cases = {"stand": dict(), "walk": dict(vx=0.5, vyaw=0.5), "10 deg lean": dict(lean_deg=10, hold=(0, 5)),
                 "short shove": dict(lean_deg=30, hold=(0.5, 1.0))}
        for name, kw in cases.items():
            fired, _ = run(**kw)
            self.assertIsNone(fired, name)


class Analyse(unittest.TestCase):
    def test_finds_a_shaking_knee(self):
        t = np.arange(0, 3, 0.002)
        n = len(t)
        cols = {c: np.zeros(n) for c in sl.COLUMNS}
        cols["t"] = t
        cols["pitch"] = np.where(t > 1, math.radians(30), 0.0)
        cols["dq_l_knee"] = np.where(t > 1, 5 * np.sin(2 * math.pi * 5 * t), 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shake.csv"
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(sl.COLUMNS)
                w.writerows(np.column_stack([cols[c] for c in sl.COLUMNS]))
            ws = sl.windows(sl.load(path))
        shook = [w for w in ws if w[2]]
        self.assertEqual({j for w in shook for j in w[2]}, {"l_knee"})
        self.assertTrue(all(w[0] >= 1.0 for w in shook))
        hz = shook[0][2]["l_knee"][0]
        self.assertAlmostEqual(hz, 5.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()

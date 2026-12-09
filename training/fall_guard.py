"""What Lindy does when live following stops because it is falling: brace for the fall, then go limp.

Until now a fall stop (live_safety.problem: the trunk 40 deg off where the suit wants it) went straight to
Damping: the motors only resist motion and Lindy drops like a puppet with its arms wherever they were. FallGuard
instead, for BRACE["hold"] s, drives every joint to a brace pose picked by which way Lindy is falling (front,
back or side): knees bent to drop the hips, arms pulled in so the Inspire hands don't hit first, chin tucked.
Then Damping, as before.

The brace poses are not hand-made: fall_check.py searched them in MuJoCo (2026-12-09), shoving the live policy
over in every direction during suit takes and scoring how fast the hands (x3), head (x2), arms and trunk hit the
floor. `python training/fall_check.py <policy> <takes...>` compares Damping with FallGuard on new shoves.

FallGuard has no robot or MuJoCo code: lindy_live_guarded.py uses it on Lindy and in --sim, fall_check.py in the
test bench. Joint order: booster_deploy's real order (= T1_23dof.xml's), as lindy_deploy.T1_LIMITS.
"""
import math

import numpy as np

# Joint indices in booster_deploy's real order
HEAD_PITCH = 1
L_SHOULDER_PITCH, L_SHOULDER_ROLL, L_ELBOW_PITCH, L_ELBOW_YAW = 2, 3, 4, 5
R_SHOULDER_PITCH, R_SHOULDER_ROLL, R_ELBOW_PITCH, R_ELBOW_YAW = 6, 7, 8, 9
LEGS = (11, 17)           # hip pitch of each leg; hip roll +1, hip yaw +2, knee +3, ankle pitch +4, ankle roll +5

# One brace per fall direction, from fall_check.py's search. crouch: 0 = standing knees, 1 = deep squat;
# back: 0 = squat over the feet, 1 = sit back; head: head pitch (rad, + = chin down); sp/sr/ep/ey: shoulder
# pitch, shoulder roll (inward from straight out), elbow pitch, elbow yaw (rad, left arm; the right is mirrored);
# gain: times the policy's PD gains; blend: s to reach the pose; hold: s before Damping.
BRACE = {
    "front": {"crouch": 0.89, "back": 0.27, "head": 0.52, "sp": 0.64, "sr": 0.46, "ep": -0.32, "ey": -0.66,
        "gain": 1.89, "blend": 0.38, "hold": 0.31},
    "back": {"crouch": 0.02, "back": 0.47, "head": 0.53, "sp": -0.01, "sr": 1.21, "ep": 0.84, "ey": 0.26,
        "gain": 1.73, "blend": 0.38, "hold": 0.30},
    "side": {"crouch": 0.31, "back": 0.50, "head": 0.77, "sp": -0.40, "sr": 0.86, "ep": -0.47, "ey": -0.41,
        "gain": 1.70, "blend": 0.32, "hold": 0.96},
}
MAX_GAIN = 2.0            # the search's upper bound; Booster's own stand uses higher gains than the policy's


def up_axis(quat_wxyz):
    """The trunk's up axis in its own heading frame (x forward, y left)."""
    w, x, y, z = quat_wxyz
    up = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * up[0] + s * up[1], -s * up[0] + c * up[1], up[2]])


def fall_direction(quat_wxyz):
    """"front", "back" or "side": where the trunk is tipping."""
    u = up_axis(quat_wxyz)
    a = math.degrees(math.atan2(u[1], u[0]))
    if -45.0 <= a <= 45.0:
        return "front"
    return "back" if abs(a) >= 135.0 else "side"


def brace_pose(p, default_q, lo, hi):
    """23 joint targets for brace parameters `p`, starting from Booster's standing pose `default_q`."""
    q = np.array(default_q, float)
    c, back = p["crouch"], p["back"]
    hip = -0.2 + c * (-1.3 + 0.7 * back)
    knee = 0.4 + c * 1.6
    ankle = -0.2 + c * (-0.4 - 0.25 * back)
    for o in LEGS:
        q[o], q[o + 3], q[o + 4] = hip, knee, ankle
    q[HEAD_PITCH] = p["head"]
    q[L_SHOULDER_PITCH] = q[R_SHOULDER_PITCH] = p["sp"]
    q[L_SHOULDER_ROLL], q[R_SHOULDER_ROLL] = -p["sr"], p["sr"]
    q[L_ELBOW_PITCH] = q[R_ELBOW_PITCH] = p["ep"]
    q[L_ELBOW_YAW], q[R_ELBOW_YAW] = -p["ey"], p["ey"]
    return np.clip(q, lo, hi)


class FallGuard:
    """Call start() when following stops for a fall, then once per 50 Hz step: (targets, gain) while bracing, None
    once it is time for Damping. gain multiplies the PD gains the policy ran with."""

    def __init__(self, default_q, lo, hi, dt, brace=None):
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.default_q, self.lo, self.hi, self.dt = np.asarray(default_q, float), lo, hi, dt
        self.brace = BRACE if brace is None else brace
        for p in self.brace.values():
            if not 0 < p["gain"] <= MAX_GAIN:
                raise ValueError("brace gain %.2f outside (0, %.1f]" % (p["gain"], MAX_GAIN))
        self.direction = self.p = self.q0 = self.goal = None
        self.t = 0.0

    def start(self, q, quat_wxyz):
        self.direction = fall_direction(quat_wxyz)
        self.p = self.brace[self.direction]
        self.q0 = np.clip(np.asarray(q, float), self.lo, self.hi)
        self.goal = brace_pose(self.p, self.default_q, self.lo, self.hi)
        self.t = 0.0

    def __call__(self):
        if self.p is None:
            raise RuntimeError("FallGuard.start() was not called")
        self.t += self.dt
        if self.t > self.p["hold"]:
            return None
        a = min(1.0, self.t / self.p["blend"])
        return self.q0 + a * (self.goal - self.q0), self.p["gain"]

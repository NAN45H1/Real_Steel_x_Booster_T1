"""The safety filter between a live policy and Lindy's motors (lindy_live.py), and the checks that stop it.

Every 50 Hz step, the policy's joint targets go through SafetyFilter before they reach the motors:
  1. ramp-in: for the first RAMP_SECONDS the targets blend from where Lindy stands to the policy's targets;
  2. speed: no target moves more than MAX_SPEED rad/s (a suit glitch or a policy spike can't snap a joint);
  3. torque: the target is kept where the motor's PD torque, kp * (target - q) - kd * dq, stays under
     torque_fraction of its effort limit at that moment (0.7 for first runs; at 1.0 this is only the motor's
     own limit, so it changes nothing);
  4. joint limits: LIMIT_MARGIN inside each limit (lindy_deploy.py's bounds).
problem() says when to stop following altogether: the trunk tilted more than OFF_TARGET_LIMIT away from where
the suit wants it (Lindy is falling), the trunk tilted over TILT_LIMIT at all (for first runs: also stops when
YOU lean over that far), or no suit frame for STREAM_TIMEOUT. Lindy then goes to Damping (tilt) or Booster's
Walking mode (suit lost).

`python training/lindy_follow.py safety <policy> <take>` checks all of this in MuJoCo by breaking things on
purpose: the suit cutting out, a glitched suit frame, a shove, and a shove hard enough to tip Lindy over.
"""
import math

import numpy as np

# Training (mj_env / mjw_env act) applies the same joint limits and MAX_SPEED to every target, so the policy has
# learned with them. Anything else here the policy never saw: in MuJoCo a 2 s ramp-in, a 12 rad/s limit or a
# torque cap made of target clamps each made it fall on suit takes it follows fine without them. So those are
# off by default (ramp 0, torque_fraction 1.0) and only for experiments.
RAMP_SECONDS = 0.0
MAX_SPEED = 40.0         # rad/s per joint target (0.8 rad per 50 Hz step): catches a glitched suit frame
TORQUE_FRACTION = 1.0    # 1.0 = no cap. Booster's motor command has no torque limit field; capping by
                         # clamping targets weakened balance even at 1.0, so it is not done unless asked (< 1)
TILT_LIMIT = 0.6         # rad of trunk roll or pitch, as lindy_deploy.py (the robot's own check uses this too)
OFF_TARGET_LIMIT = 0.7   # rad between Lindy's trunk up-axis and the target's. Booster's own dance policy leans ~29 deg off
                         # its target and recovers; 40 deg still stops a real fall in MuJoCo before the trunk is low
OWN_TILT_MIN = 0.5       # rad: ... unless the trunk is this near upright, or leans the target's way (SAME_WAY), only
SAME_WAY = 0.5           # less far: then it is following carefully, not falling
STREAM_TIMEOUT = 0.25    # s without a suit frame, as live_suit.py


class SafetyFilter:
    """Joint targets (any fixed joint order, numpy) -> targets that are safe to send. `lo`, `hi`, `kp` and
    `effort` are per joint in that order."""

    def __init__(self, lo, hi, kp, effort, dt, kd=None, torque_fraction=TORQUE_FRACTION, max_speed=MAX_SPEED,
                 ramp=RAMP_SECONDS):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.kp = np.asarray(kp, float)
        self.kd = np.zeros_like(self.kp) if kd is None else np.asarray(kd, float)
        self.reach = torque_fraction * np.asarray(effort, float) / self.kp
        self.capped = torque_fraction < 1.0
        self.step = max_speed * dt
        self.dt, self.ramp = dt, ramp
        self.start_pose = self.prev = None
        self.t = 0.0

    def start(self, q):
        """Call once with the joint positions Lindy is standing in when following starts."""
        self.start_pose = np.clip(np.asarray(q, float), self.lo, self.hi)
        self.prev = self.start_pose.copy()
        self.t = 0.0

    def __call__(self, targets, q, dq=None):
        targets, q = np.asarray(targets, float), np.asarray(q, float)
        lead = 0.0 if dq is None else self.kd * np.asarray(dq, float) / self.kp   # where the D term leaves zero torque
        self.t += self.dt
        if self.ramp > 0:
            a = min(1.0, self.t / self.ramp)
            targets = self.start_pose + a * (targets - self.start_pose)
        targets = np.clip(targets, self.prev - self.step, self.prev + self.step)
        if self.capped:
            targets = np.clip(targets, q + lead - self.reach, q + lead + self.reach)
        targets = np.clip(targets, self.lo, self.hi)
        self.prev = targets
        return targets


def tilt(quat_wxyz):
    """Trunk roll and pitch (rad) from its orientation quaternion (w, x, y, z)."""
    w, x, y, z = quat_wxyz
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return roll, pitch


def up_axis(quat_wxyz):
    """The trunk's up axis in its own heading frame (so a different heading doesn't count as tilt)."""
    w, x, y, z = quat_wxyz
    up = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * up[0] + s * up[1], -s * up[0] + c * up[1], up[2]])


def _short_of(up, target_up):
    """True if the trunk leans the same way as the target, only less: careful, not falling. A deep human bend
    (walk3: 74 deg) that Lindy follows only part way is that (2026-12-06)."""
    own = math.acos(max(-1.0, min(1.0, float(up[2]))))
    want = math.acos(max(-1.0, min(1.0, float(target_up[2]))))
    if own < OWN_TILT_MIN:
        return True                                   # nearly upright: not falling, whatever the target does
    if own >= want:
        return False
    a, b = up[:2] / np.linalg.norm(up[:2]), target_up[:2] / np.linalg.norm(target_up[:2])
    return float(a @ b) > math.cos(SAME_WAY)


def problem(quat_wxyz, stream_age, target_quat_wxyz=None):
    """Why following must stop now, or None."""
    if target_quat_wxyz is not None:
        off = math.acos(max(-1.0, min(1.0, float(up_axis(quat_wxyz) @ up_axis(target_quat_wxyz)))))
        if off > OFF_TARGET_LIMIT and not _short_of(up_axis(quat_wxyz), up_axis(target_quat_wxyz)):
            return "trunk %.0f deg off the target (falling)" % math.degrees(off)
    roll, pitch = tilt(quat_wxyz)
    if target_quat_wxyz is None and (abs(roll) > TILT_LIMIT or abs(pitch) > TILT_LIMIT):  # no target to compare
        return "trunk tilted %.0f deg" % math.degrees(max(abs(roll), abs(pitch)))
    if stream_age > STREAM_TIMEOUT:
        return "no suit frame for %.2f s" % stream_age
    return None

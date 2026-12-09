"""Short look-ahead for the live target: where your joints will be `lead` seconds from now, from how they move now.

Lindy's joints trail the suit's target (motors, policy and stream all take time). The policy times its moves
mostly by the target's joint SPEEDS (it trained with a 0-100 ms late target), so both the angles and the speeds
are moved ahead: a quadratic fit to each joint's last `window` frames, read off `lead` s later.
arms_only: only shoulders and elbows (predicting the legs made balance worse in MuJoCo with suit jitter).
Trunk orientation passes through unchanged. Measured with live_latency.py; used by lindy_live_fast.py.
"""
import numpy as np

import live_suit
import rokoko_to_t1 as rt


class LeadTarget(live_suit.LiveTarget):
    """live_suit.LiveTarget with joint angles and speeds predicted `lead` s ahead. lead 0 = LiveTarget exactly."""

    def __init__(self, sim2mj, dt, lead, window=4, arms_only=True):
        super().__init__(sim2mj, dt)
        if not 0 <= lead <= 0.2:
            raise ValueError("lead must be between 0 and 0.2 s")
        if window < 3:
            raise ValueError("window must be at least 3 frames (a quadratic fit)")
        self.lead, self.window = lead, window
        names = [rt.JOINTS[m] for m in self.sim2mj]   # the policy's joint order
        self.only = [k for k, n in enumerate(names) if "shoulder" in n or "elbow" in n] if arms_only else None
        self.history = []
        # least squares of q(t) = c0 + c1 t + c2 t^2 over the last `window` frames (t <= 0); rows give c0, c1, c2
        t = np.arange(-(window - 1), 1, dtype=float) * dt
        self.fit = np.linalg.pinv(np.stack([np.ones_like(t), t, t * t], axis=1))

    def __call__(self, qpos):
        joints, speed, trunk = super().__call__(qpos)
        self.history = (self.history + [joints])[-self.window:]
        if self.lead == 0 or len(self.history) < self.window:
            return joints, speed, trunk
        c0, c1, c2 = self.fit @ np.asarray(self.history)
        h = self.lead
        ahead, ahead_speed = c0 + c1 * h + c2 * h * h, c1 + 2 * c2 * h
        if self.only is None:
            return ahead, ahead_speed, trunk
        joints, speed = joints.copy(), speed.copy()
        joints[self.only], speed[self.only] = ahead[self.only], ahead_speed[self.only]
        return joints, speed, trunk


def lead_target(lead, window=4, arms_only=True):
    """A drop-in for live_suit.LiveTarget(sim2mj, dt) that predicts `lead` s ahead."""
    return lambda sim2mj, dt: LeadTarget(sim2mj, dt, lead, window, arms_only)

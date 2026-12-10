"""Stop Lindy's shaking: put it in Damping when Booster's walking controller fights a lean it can't get out of.

Why (2026-12-10): with only Booster's app driving, Lindy shakes ("convulses") when something holds it at a lean,
such as the gantry strap or a hand. In MuJoCo, Booster's T1 walking network held at 20-40 deg of lean swings its
knees and ankles back and forth at 4-6 Hz for as long as it is held; let go, it is upright again in half a
second. Its own fall stop only fires past 60 deg. So this program, run ON Lindy beside the Booster app, watches
rt/low_state and asks for Damping once Lindy has leaned over TILT (peak in the last WINDOW) with its legs shaking for HOLD seconds.

    python3 training/lindy_shake_guard.py              # guard: Damping when it shakes at a lean
    python3 training/lindy_shake_guard.py --watch-only # only print when it would have

Damping is limp: in the gantry Lindy hangs; held by hand or free-standing it drops, so hold it or use the gantry.
It never sends joint commands and asks for no other mode; the Booster app stays in control otherwise.
"""
import argparse
import collections
import math
import signal
import sys
import threading
import time

import numpy as np

import lindy_shake_log as sl

TILT = math.radians(20)   # trunk roll or pitch; Booster's walking network stands back up from less on its own
HOLD = 0.3                # s the lean and the shaking must last
WINDOW = 0.5              # s of joint speeds the shaking is judged on (as lindy_shake_log.py)
MIN_LEG_JOINTS = 2        # leg joints shaking at once
LEGS = [i for i, j in enumerate(sl.JOINTS) if j[2:5] in ("hip", "kne", "ank")]


class Guard:
    """Feed it every rt/low_state sample; it says when Lindy has been shaking at a lean for HOLD seconds."""

    def __init__(self, dt):
        self.dt = dt
        n = max(4, int(round(WINDOW / dt)))
        self.speeds = collections.deque(maxlen=n)
        self.tilts = collections.deque(maxlen=n)  # the shaking rocks the trunk in and out of TILT: judge its peak
        self.since = None

    def shaking_legs(self):
        dq = np.array(self.speeds)
        return [sl.JOINTS[i] for i in LEGS if self._shakes(dq[:, i])]

    def _shakes(self, dq):
        hz, rms = sl.shaking(dq, self.dt)
        return hz >= sl.MIN_SHAKE_HZ and rms >= sl.MIN_SHAKE_SPEED

    def update(self, t, roll, pitch, dq):
        """True once the lean and leg shaking have lasted HOLD seconds."""
        self.speeds.append(np.array(dq, float))  # a copy: the caller may reuse its buffer
        self.tilts.append(max(abs(roll), abs(pitch)))
        bad = (max(self.tilts) > TILT and len(self.speeds) == self.speeds.maxlen
               and len(self.shaking_legs()) >= MIN_LEG_JOINTS)
        if not bad:
            self.since = None
            return False
        if self.since is None:
            self.since = t
        return t - self.since >= HOLD


def guard(net, watch_only):
    import booster_robotics_sdk_python as sdk
    sdk.ChannelFactory.Instance().Init(0, net)
    client = sdk.B1LocoClient()
    client.Init()
    lock, latest = threading.Lock(), []

    def on_low(msg):
        s = (time.monotonic(), tuple(msg.imu_state.rpy), [m.dq for m in msg.motor_state_serial])
        with lock:
            latest.append(s)

    sub = sdk.B1LowStateSubscriber(on_low)
    sub.InitChannel()
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    print("Guarding (%s). Ctrl-C to stop." % ("watch only" if watch_only else "Damping when Lindy shakes at a lean"),
          flush=True)
    g, last_t, fired_at = None, None, None
    while not stop:
        time.sleep(0.01)
        with lock:
            batch, latest[:] = list(latest), []
        for t, rpy, dq in batch:
            if len(dq) != len(sl.JOINTS):
                raise SystemExit("robot reports %d joints; this is for the 23-joint T1" % len(dq))
            if g is None and last_t is not None:
                g = Guard(t - last_t if t > last_t else 0.002)
            last_t = t
            if g is None or not g.update(t, rpy[0], rpy[1], dq):
                continue
            if fired_at is not None and t - fired_at < 3.0:
                continue
            fired_at = t
            print("%s: leaning %.0f deg, shaking %s" % (time.strftime("%H:%M:%S"), math.degrees(max(abs(rpy[0]),
                  abs(rpy[1]))), ", ".join(g.shaking_legs())), flush=True)
            if not watch_only:
                try:
                    r = client.ChangeMode(sdk.RobotMode.kDamping)
                    print("  -> Damping%s" % ("" if r in (None, 0) else " refused: code %s" % r), flush=True)
                except Exception as e:  # the SDK raises on a refused request
                    print("  -> Damping failed: %s" % e, flush=True)
        if last_t is not None and time.monotonic() - last_t > 1.0:
            print("no rt/low_state for 1 s: is this running on Lindy?", flush=True)
            last_t = None
    sub.CloseChannel()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch-only", action="store_true", help="print when it would switch to Damping, do nothing")
    ap.add_argument("--net", default="127.0.0.1", help="network interface address for the SDK (on Lindy: 127.0.0.1)")
    args = ap.parse_args(argv)
    guard(args.net, args.watch_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())

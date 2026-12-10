"""Record what Lindy's joints and IMU do while Booster's own app drives it, and find where it shakes.

Listen-only: this subscribes to rt/low_state through Booster's SDK and never sends a command or changes a mode,
so the Booster app (or remote) stays in full control. Run it ON Lindy, then reproduce the shaking:

    python3 training/lindy_shake_log.py record shake.csv          # Ctrl-C to stop
    python3 training/lindy_shake_log.py analyse shake.csv         # anywhere (needs numpy only)

`analyse` cuts the log into WINDOW-second windows and calls a joint "shaking" in a window when its speed swings
back and forth fast (speed changes sign at least MIN_SHAKE_HZ times a second) and hard (speed RMS over
MIN_SHAKE_SPEED). For each shaking stretch it prints when, the trunk tilt then, which joints, how fast they
swing (Hz), and their torque. A few Hz with big swings = the walking controller stepping/fighting; tens of Hz
with small swings = a motor's own loop oscillating (gains, load, a loose part). The thresholds are first guesses.
"""
import argparse
import csv
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np

JOINTS = ["aahead_yaw", "aahead_pitch",
          "l_shoulder_pitch", "l_shoulder_roll", "l_elbow_pitch", "l_elbow_yaw",
          "r_shoulder_pitch", "r_shoulder_roll", "r_elbow_pitch", "r_elbow_yaw",
          "waist_yaw",
          "l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee", "l_ankle_pitch", "l_ankle_roll",
          "r_hip_pitch", "r_hip_roll", "r_hip_yaw", "r_knee", "r_ankle_pitch", "r_ankle_roll"]  # Booster's order
WINDOW = 0.5            # s
MIN_SHAKE_HZ = 4.0      # speed sign changes per second / 2 = swings per second
MIN_SHAKE_SPEED = 1.0   # rad/s RMS of joint speed in the window
COLUMNS = (["t", "roll", "pitch", "yaw", "gx", "gy", "gz"] + ["q_" + j for j in JOINTS] + ["dq_" + j for j in JOINTS]
           + ["tau_" + j for j in JOINTS] + ["temp_" + j for j in JOINTS])


# -- record (on Lindy) --------------------------------------------------------------------------------------------

def row(msg, t):
    motors = msg.motor_state_serial
    if len(motors) != len(JOINTS):
        raise SystemExit("robot reports %d joints; this is for the 23-joint T1" % len(motors))
    return ([t] + list(msg.imu_state.rpy) + list(msg.imu_state.gyro) + [m.q for m in motors]
            + [m.dq for m in motors] + [m.tau_est for m in motors] + [m.temperature for m in motors])


def record(path, net):
    import booster_robotics_sdk_python as sdk
    rows, t0 = [], time.monotonic()
    sdk.ChannelFactory.Instance().Init(0, net)
    sub = sdk.B1LowStateSubscriber(lambda msg: rows.append(row(msg, time.monotonic() - t0)))
    sub.InitChannel()
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    print("Recording (listen-only; the Booster app stays in control). Ctrl-C to stop.", flush=True)
    shown = 0
    while not stop:
        time.sleep(1.0)
        if len(rows) == shown:
            print("no rt/low_state for 1 s: is this running on Lindy?", flush=True)
        shown = len(rows)
        if rows:
            r = rows[-1]
            print("%6.1f s  %5d samples  roll %+5.1f  pitch %+5.1f deg" % (r[0], len(rows), math.degrees(r[1]),
                                                                       math.degrees(r[2])), flush=True)
    sub.CloseChannel()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(list(rows))
    print("wrote %d samples to %s" % (len(rows), path))


# -- analyse (anywhere) -------------------------------------------------------------------------------------------

def load(path):
    with open(path) as f:
        header = next(csv.reader(f))
    if header != COLUMNS:
        raise SystemExit("%s is not a lindy_shake_log.py recording" % path)
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return {name: data[:, i] for i, name in enumerate(COLUMNS)}


def shaking(dq, dt):
    """(swings per second, speed RMS) of one joint's speed over a window."""
    flips = np.count_nonzero(np.diff(np.signbit(dq)))
    return flips / 2 / (len(dq) * dt), float(np.sqrt(np.mean(dq ** 2)))


def windows(log):
    """Per window: (start s, tilt deg, {joint: (Hz, rms, |tau| max)}) for the joints that shake."""
    t = log["t"]
    dt = float(np.median(np.diff(t)))
    n = max(4, int(round(WINDOW / dt)))
    out = []
    for s in range(0, len(t) - n + 1, n):
        sl = slice(s, s + n)
        tilt = math.degrees(float(np.max(np.maximum(np.abs(log["roll"][sl]), np.abs(log["pitch"][sl])))))
        bad = {}
        for j in JOINTS:
            hz, rms = shaking(log["dq_" + j][sl], dt)
            if hz >= MIN_SHAKE_HZ and rms >= MIN_SHAKE_SPEED:
                bad[j] = (hz, rms, float(np.max(np.abs(log["tau_" + j][sl]))))
        out.append((float(t[s]), tilt, bad))
    return out


def analyse(path):
    log = load(path)
    ws = windows(log)
    dt = float(np.median(np.diff(log["t"])))
    print("%s: %.1f s, %.0f Hz, max tilt %.0f deg" % (path, log["t"][-1] - log["t"][0], 1 / dt,
                                                     max(w[1] for w in ws)))
    shook = [w for w in ws if w[2]]
    if not shook:
        print("no shaking found (no joint swung >= %.0f Hz at >= %.1f rad/s RMS)" % (MIN_SHAKE_HZ, MIN_SHAKE_SPEED))
        return
    for start, tilt, bad in shook:
        top = sorted(bad.items(), key=lambda kv: -kv[1][1])[:5]
        print("%6.1f s  tilt %3.0f deg  " % (start, tilt) + ", ".join(
            "%s %.0f Hz %.1f rad/s %.0f Nm" % (j, hz, rms, tau) for j, (hz, rms, tau) in top))
    calm = [w[1] for w in ws if not w[2]]
    print("shaking in %d of %d windows; tilt while shaking %.0f-%.0f deg, while calm up to %.0f deg"
          % (len(shook), len(ws), min(w[1] for w in shook), max(w[1] for w in shook), max(calm) if calm else 0))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="on Lindy: listen to rt/low_state and save it")
    r.add_argument("csv")
    r.add_argument("--net", default="127.0.0.1", help="network interface address for the SDK (on Lindy: 127.0.0.1)")
    a = sub.add_parser("analyse", help="find the shaking in a recording")
    a.add_argument("csv")
    args = ap.parse_args(argv)
    if args.cmd == "record":
        record(Path(args.csv), args.net)
    else:
        analyse(args.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())

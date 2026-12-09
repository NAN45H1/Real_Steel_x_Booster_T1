"""Follow me with hands: Lindy's body follows the suit (lindy_live_run.py) and its Inspire hands follow the
Smartgloves (lindy_hands_live.py), from one command. What the app runs when "Hands too" is ticked.

    python3 training/lindy_follow_hands.py training/policies/general --seconds 10 --go \\
        --left serial:/dev/ttyUSB0 --right modbus:192.168.11.210

Only one program can listen on the suit port, so the hands program takes 14043 and forwards every packet to
14044, where the body runner listens (both programs unchanged; this only starts them together).
Typed lines (o / c + Enter: calibrate the gloves open / closed) reach the hands program. The body runner
with --go reads no keys.

The hands are a helper: if they fail to start or stop answering, the body keeps following and the reason is
printed. When the body stops (time, Stop, Ctrl-C, suit lost, safety), the hands open slowly and exit.
"""
import argparse
import signal
import subprocess
import sys
import time
from pathlib import Path

import lindy_live_run as live_run

HERE = Path(__file__).resolve().parent
RELAY_PORT = 14044
HANDS_START = 1.5   # s for the hands program to open the hands and take the suit port
HANDS_STOP = 5.0    # s for the hands to open before the program is killed


def hands_command(left, right, seconds):
    argv = [sys.executable, str(HERE / "lindy_hands_live.py"), "--relay", str(RELAY_PORT)]
    argv += (["--left", left] if left else []) + (["--right", right] if right else [])
    return argv + ([] if seconds is None else ["--seconds", "%g" % (seconds + 15)])  # outlives the body run


def stop_hands(proc):
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)   # lindy_hands_live opens both hands slowly on Ctrl-C
    try:
        proc.wait(HANDS_STOP)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def main(argv=None, sdk=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--status")
    ap.add_argument("--left", help="left hand, e.g. serial:/dev/ttyUSB0")
    ap.add_argument("--right", help="right hand, e.g. modbus:192.168.11.210")
    args = ap.parse_args(argv)
    if not (args.left or args.right):
        ap.error("give --left and/or --right")

    print("Hands: starting (%s)." % ", ".join(s for s in (args.left, args.right) if s), flush=True)
    hands = subprocess.Popen(hands_command(args.left, args.right, args.seconds))
    time.sleep(HANDS_START)
    if hands.poll() is not None:
        raise SystemExit("Hands program exited at start (code %d): see above. Nothing moved." % hands.returncode)
    body = [args.policy, "--port", str(RELAY_PORT)] + (["--seconds", "%g" % args.seconds] if args.seconds else [])
    body += (["--go"] if args.go else []) + (["--status", args.status] if args.status else [])
    try:
        return live_run.main(body, sdk=sdk)
    finally:
        stop_hands(hands)
        print("Hands: opened and stopped.", flush=True)


if __name__ == "__main__":
    sys.exit(main())

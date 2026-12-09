"""Lindy's hands follow your Smartgloves, alongside lindy_live.py (which drives the body).

    python training/lindy_hands_live.py --left fake-serial --right fake-modbus --preview   # bench test, no hands
    python training/lindy_hands_live.py --left serial:/dev/ttyUSB0 --right modbus:192.168.11.210
    python training/lindy_live.py training/policies/general --port 14044                     # body, second terminal

Only one program can listen on Rokoko's UDP port, so this one takes it (14043) and forwards every packet
unchanged to --relay (default 14044), where lindy_live.py listens. lindy_live.py itself is unchanged; the hook
is just its existing --port option. Without lindy_live.py running, the forwarded packets go nowhere.

Glove mapping and calibration are lindy_hands.py's (o / c + Enter here to calibrate open / closed).
Hand specs: lindy_hand_drivers.py. Defaults on start: speed 500, force limit 500 g (Inspire's 0..1000 and
grams). Each hand gets at most --rate commands per second, and only when its target changed.

Safety: if the glove stream stops for 0.5 s the hands hold where they are (nothing is dropped). Ctrl-C or
q opens both hands slowly and exits. A hand that stops answering is reported and skipped; the other keeps
going. Hands can pinch: keep fingers out of them.
"""
import argparse
import sys
import time

import lindy_hand_drivers as drivers
import lindy_hands as lh
from lindy_hands import rokoko

STREAM_TIMEOUT = 0.5


class HandOutput:
    """One hand: sends a target only when it changed and the rate allows; reports and stops on failure."""

    def __init__(self, side, spec, speed, force, rate):
        self.side, self.spec, self.period = side, spec, 1.0 / rate
        self.hand, self.cleanup = drivers.open_hand(spec)
        self.hand.clear_errors()
        self.hand.set_speeds([speed] * 6)
        self.hand.set_forces([force] * 6)
        self.last, self.sent_at, self.error = None, 0.0, None

    def send(self, target, now):
        if self.error or target is None or target == self.last or now - self.sent_at < self.period:
            return
        try:
            self.hand.set_angles(target)
        except (drivers.HandError, drivers.rh56.ProtocolError, OSError) as e:
            self.error = str(e)
            print("\n%s hand (%s) stopped answering: %s" % (self.side, self.spec, e), flush=True)
            return
        self.last, self.sent_at = target, now

    def open_and_close(self):
        if not self.error:
            try:
                self.hand.set_speeds([300] * 6)
                self.hand.set_angles(lh.OPEN)
            except (drivers.HandError, drivers.rh56.ProtocolError, OSError) as e:
                print("%s hand: could not open: %s" % (self.side, e))
        self.cleanup()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", help="left hand spec, e.g. serial:/dev/ttyUSB0 or fake-serial")
    ap.add_argument("--right", help="right hand spec, e.g. modbus:192.168.11.210 or fake-modbus")
    ap.add_argument("--port", type=int, default=rokoko.DEFAULT_PORT, help="Rokoko Studio stream port")
    ap.add_argument("--relay", type=int, default=14044, help="forward the stream here for lindy_live.py (0 = off)")
    ap.add_argument("--actor")
    ap.add_argument("--calibration", default=lh.DEFAULT_CALIBRATION)
    ap.add_argument("--speed", type=int, default=500)
    ap.add_argument("--force", type=int, default=500)
    ap.add_argument("--rate", type=float, default=50.0, help="max commands per second per hand")
    ap.add_argument("--preview", action="store_true", help="also show the targets on Inspire's hand model")
    ap.add_argument("--seconds", type=float, help="stop after SECONDS")
    args = ap.parse_args(argv)
    if not (args.left or args.right):
        ap.error("give --left and/or --right")

    mapper = lh.BothHands(args.calibration, actor=args.actor)
    outputs = {}
    try:
        for side, spec in (("left", args.left), ("right", args.right)):
            if spec:
                outputs[side] = HandOutput(side, spec, args.speed, args.force, args.rate)
        receiver = rokoko.StudioReceiver(args.port, relay=("127.0.0.1", args.relay) if args.relay else None)
        run(mapper, outputs, receiver, args.preview, args.seconds)
    finally:
        for out in outputs.values():
            out.open_and_close()
    return 0


def run(mapper, outputs, receiver, preview, seconds):
    print("Listening on UDP %d%s. o / c + Enter = calibrate open / closed, q + Enter or Ctrl-C = stop."
          % (receiver.port, " -> forwarding to %s:%d" % receiver.relay if receiver.relay else ""), flush=True)
    viewer = None
    if preview:
        import mujoco.viewer
        view = lh.HandPreview()
        viewer = mujoco.viewer.launch_passive(view.model, view.data)
        view.camera(viewer.cam)
    start = last_frame = last_print = time.monotonic()
    targets = {s: None for s in lh.SIDES}
    try:
        while seconds is None or time.monotonic() - start < seconds:
            now = time.monotonic()
            frame = receiver.poll()
            if frame is not None:
                targets, last_frame = mapper.update(frame), now
            live = now - last_frame < STREAM_TIMEOUT
            for side, out in outputs.items():
                out.send(targets[side] if live else None, now)  # stream lost: hold
            key = lh._stdin_key()
            if key in ("o", "c"):
                pose = "open" if key == "o" else "closed"
                try:
                    print("calibrated %s on %s" % (pose, ", ".join(mapper.calibrate(pose))), flush=True)
                except RuntimeError as e:
                    print(e, flush=True)
            elif key == "q":
                break
            if viewer is not None:
                if not viewer.is_running():
                    break
                view.set(targets if live else {})
                viewer.sync()
            if now - last_print > 1.0:
                state = "   ".join("%s: %s" % (s, (out.error and "FAILED") or out.last or "waiting")
                                   for s, out in outputs.items())
                print("  %s%s" % ("" if live else "[no glove stream] ", state), flush=True)
                last_print = now
            time.sleep(0.002)
    except KeyboardInterrupt:
        pass
    finally:
        receiver.close()
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    sys.exit(main())

"""Lindy's control app: our replacement for Booster's phone app. A web page any phone on the same Wi-Fi opens.

    python app/lindy_app.py --sim          # any PC: a MuJoCo Lindy, nothing touches the robot
    python3 app/lindy_app.py               # on Lindy (with Booster's ROS 2 setup sourced, see app/README.md)

It prints the address to open on the phone and a 6-digit code the page asks for once.

What it does: Booster's modes (Damping / Prepare / Walking / Custom), a walking joystick, head,
Booster's built-in gestures and dances, battery / tilt / temperature, an E-STOP, and our own
programs: play a trained motion (lindy_deploy.py), live suit follow (lindy_live.py), arm follow
(t1_arm_follow.py). In --sim the joystick drives Booster's walking policy in MuJoCo and motions play
in that same simulation, shown on the page.

Safety:
  - E-STOP: Damping mode at once (Lindy goes limp: gantry!), then the running program is killed, not asked: asked,
    it would hand Lindy back in Walking. Then Damping again, in case it changed the mode meanwhile.
  - Walking stops by itself when the phone stops sending (0.5 s), e.g. the page closes or Wi-Fi drops.
  - While one of our programs runs, the app sends Lindy nothing but E-STOP; the program owns the robot,
    with all its own checks (approved policy, tilt / lost state -> Damping, speed and joint limits).
  - Starting a program on the real robot needs the safety box ticked on the phone (gantry, remote in hand).
"""
import argparse
import json
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robots  # noqa: E402
import runs  # noqa: E402
import suit  # noqa: E402
import wifi  # noqa: E402

MOVE_TIMEOUT = 0.5  # s without a joystick message before walking stops
# What Claude (lindy_mcp.py) may ask for. STOP always; the rest only while a person allows it on the page
# (always in the simulator). Wi-Fi and the Claude switch itself are for people only.
CLAUDE_ALWAYS = {"/api/estop"}
CLAUDE_WHEN_ALLOWED = {"/api/mode", "/api/move", "/api/head", "/api/action", "/api/run/start", "/api/run/stop"}
TOP_SPEED = {"vx": 0.5, "vy": 0.3, "vyaw": 0.8}  # starting top speeds (m/s, m/s, rad/s); the phone can change them


class App:
    """Everything the page can ask for, independent of HTTP."""

    def __init__(self, robot, sim):
        self.robot, self.sim = robot, sim
        self.run = None
        self.top_speed = dict(TOP_SPEED)
        self.claude_allowed = sim
        self._moving_until = None
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()  # one start at a time: two programs would both drive Lindy
        threading.Thread(target=self._deadman, name="deadman", daemon=True).start()

    # -- the dead-man on walking --

    def _deadman(self):
        while True:
            time.sleep(0.05)
            until = self._moving_until
            if until is None or time.monotonic() <= until:
                continue
            try:
                self.robot.move(0.0, 0.0, 0.0)
            except robots.RobotError:
                continue  # still armed: try again until Lindy takes the stop
            with self._lock:
                if self._moving_until == until:  # else a new joystick message came meanwhile
                    self._moving_until = None

    def _busy(self):
        if self.run is not None and self.run.running:
            raise robots.RobotError("%s is running; it has Lindy. Stop it or use E-STOP." % self.run.kind)

    # -- commands --

    def state(self):
        s = {"robot": self.robot.state(), "sim": self.sim, "claude_allowed": self.claude_allowed, "run": None if self.run is None else self.run.state(),
             "modes": robots.MODES, "dances": list(robots.DANCES), "top_speed": self.top_speed,
             "limits": {"vx": robots.MAX_VX, "vy": robots.MAX_VY, "vyaw": robots.MAX_VYAW,
                        "head_pitch": robots.HEAD_PITCH, "head_yaw": robots.HEAD_YAW}}
        if self.run is not None and self.run.kind == "live":
            s["live"] = runs.live_status()
        return s

    def check_suit(self):
        """What reaches Lindy on the suit port, over a moment. Not while Follow me listens there itself."""
        if self.run is not None and self.run.running and self.run.kind == "live":
            raise robots.RobotError("Follow me is running: it shows the suit numbers itself")
        try:
            return suit.check()
        except RuntimeError as e:
            raise robots.RobotError(str(e))

    def check_claude(self, path):
        """Refuse a request from Claude that a person hasn't allowed."""
        if path in CLAUDE_ALWAYS:
            return
        if path not in CLAUDE_WHEN_ALLOWED:
            raise robots.RobotError("only a person can do this, on the app's page")
        if not self.claude_allowed:
            raise robots.RobotError("Claude may not drive Lindy right now: a person has to tick "
                                    "'Let Claude drive' on the app's page")

    def allow_claude(self, allowed):
        self.claude_allowed = allowed
        if not allowed:
            with self._lock:
                if self._moving_until is not None:
                    self._moving_until = 0.0  # expired: the dead-man stops Lindy now

    def mode(self, name):
        self._busy()
        self.robot.set_mode(name)
        if name != "walking":
            with self._lock:
                self._moving_until = None

    def speed(self, vx, vy, vyaw):
        """Top walking speeds for the joystick, inside the robot's hard caps."""
        caps = (robots.MAX_VX, robots.MAX_VY, robots.MAX_VYAW)
        for (key, value), cap in zip((("vx", vx), ("vy", vy), ("vyaw", vyaw)), caps):
            if not 0 < value <= cap:
                raise robots.RobotError("%s must be above 0 and at most %g" % (key, cap))
        self.top_speed = {"vx": vx, "vy": vy, "vyaw": vyaw}

    def move(self, vx, vy, vyaw):
        self._busy()
        t = self.top_speed
        vx, vy, vyaw = (robots.clamp(v, -t[k], t[k]) for v, k in ((vx, "vx"), (vy, "vy"), (vyaw, "vyaw")))
        moving = bool(vx or vy or vyaw)
        if moving:
            with self._lock:  # before the command: Lindy may walk even if its answer is lost
                self._moving_until = time.monotonic() + MOVE_TIMEOUT
        self.robot.move(vx, vy, vyaw)
        with self._lock:
            self._moving_until = time.monotonic() + MOVE_TIMEOUT if moving else None

    def head(self, pitch, yaw):
        self._busy()
        self.robot.head(pitch, yaw)

    def action(self, name):
        self._busy()
        if self.sim and name == "reset":
            self.robot.reset()
            return
        self.robot.action(name)

    def estop(self):
        """Damping first (it is what makes Lindy safe), then kill whatever runs, then Damping again."""
        error = self._damping()
        with self._start_lock:  # a program being started right now is killed too
            if self.run is not None and self.run.running:
                self.run.kill()
                error = self._damping()
        if self.sim:
            self.robot.stop_play()
        if error:
            raise error

    def _damping(self):
        """Ask for Damping mode; the error if Lindy refused."""
        try:
            self.robot.estop()
        except robots.RobotError as e:
            return e
        with self._lock:
            self._moving_until = None
        return None

    def policies(self):
        return runs.list_policies()

    def start(self, kind, policy, seconds, confirmed, hands=False):
        with self._start_lock:
            self._start(kind, policy, seconds, confirmed, hands)

    def _start(self, kind, policy, seconds, confirmed, hands):
        self._busy()
        if seconds is not None and seconds <= 0:
            raise robots.RobotError("seconds must be positive")
        if policy and policy not in {p["folder"] for p in runs.list_policies()}:
            raise robots.RobotError("unknown policy %s" % policy)
        if self.sim and kind == "motion":
            self.robot.play(policy, seconds)
            return
        if not self.sim and not confirmed:
            raise robots.RobotError("tick the safety box first")
        try:
            firmware = None if self.sim else self.robot.state().get("version")
            argv, cwd, answers = runs.command(kind, policy, seconds, self.sim, firmware, hands)
        except ValueError as e:
            raise robots.RobotError(str(e))
        if kind == "live":
            runs.LIVE_STATUS.unlink(missing_ok=True)  # never show the last run's numbers as this one's
        self.run = runs.Run(kind, argv, cwd, answers)

    def _robot_only(self, what):
        if self.sim:
            raise robots.RobotError("%s is for the real Lindy; the app runs in the simulator" % what)

    def wifi_networks(self):
        self._robot_only("Wi-Fi setup")
        try:
            return wifi.networks()
        except wifi.WifiError as e:
            raise robots.RobotError(str(e))

    def wifi_connect(self, ssid, password):
        self._robot_only("Wi-Fi setup")
        self._busy()
        try:
            wifi.connect(ssid, password)
        except wifi.WifiError as e:
            raise robots.RobotError(str(e))

    def send(self, text):
        if self.run is None or not self.run.running:
            raise robots.RobotError("nothing is running")
        self.run.send(text)

    def stop(self):
        if self.sim:
            self.robot.stop_play()
        if self.run is not None:
            self.run.stop()


# -- HTTP -------------------------------------------------------------------------------------------

def make_handler(app, code):
    page = (HERE / "static" / "index.html").read_bytes()
    page_v2 = (HERE / "static" / "v2.html").read_bytes()  # the follow-me-first page (new; / stays as it was)

    def num(body, key, default=None):
        v = body.get(key, default)
        return None if v is None else float(v)

    posts = {
        "/api/mode": lambda b: app.mode(b["mode"]),
        "/api/move": lambda b: app.move(num(b, "vx"), num(b, "vy"), num(b, "vyaw")),
        "/api/speed": lambda b: app.speed(num(b, "vx"), num(b, "vy"), num(b, "vyaw")),
        "/api/head": lambda b: app.head(num(b, "pitch"), num(b, "yaw")),
        "/api/action": lambda b: app.action(b["action"]),
        "/api/estop": lambda b: app.estop(),
        "/api/run/start": lambda b: app.start(b["kind"], b.get("policy"), num(b, "seconds"), bool(b.get("confirmed")),
                                                   bool(b.get("hands"))),
        "/api/run/send": lambda b: app.send(b.get("text", "")),
        "/api/run/stop": lambda b: app.stop(),
        "/api/wifi/connect": lambda b: app.wifi_connect(b["ssid"], b.get("password", "")),
        "/api/claude": lambda b: app.allow_claude(bool(b["allowed"])),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, status, body, ctype="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self):
            query = parse_qs(urlsplit(self.path).query)
            if code is None or self.headers.get("X-Lindy-Code") == code or query.get("code") == [code]:
                return True
            self._send(401, {"error": "wrong code"})
            return False

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            if path == "/v2":
                return self._send(200, page_v2, "text/html; charset=utf-8")
            if not self._authorized():
                return
            if path == "/api/state":
                return self._send(200, app.state())
            if path == "/api/policies":
                return self._send(200, app.policies())
            if path == "/api/wifi":
                try:
                    return self._send(200, app.wifi_networks())
                except robots.RobotError as e:
                    return self._send(409, {"error": str(e)})
            if path == "/api/suit":
                try:
                    return self._send(200, app.check_suit())
                except robots.RobotError as e:
                    return self._send(409, {"error": str(e)})
            if path == "/api/logs.zip":
                return self._send(200, runs.logs_zip(), "application/zip")
            if path == "/api/frame.jpg":
                jpeg = app.robot.frame()
                return self._send(200, jpeg, "image/jpeg") if jpeg else self._send(404, {"error": "no picture"})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._authorized():
                return
            fn = posts.get(self.path)
            if fn is None:
                return self._send(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.headers.get("X-Lindy-Client") == "claude":
                    app.check_claude(self.path)
                    body.pop("confirmed", None)  # the safety box is a person's word, never Claude's
                fn(body)
            except robots.RobotError as e:
                return self._send(409, {"error": str(e)})
            except (KeyError, ValueError, TypeError) as e:
                return self._send(400, {"error": "bad request: %s" % e})
            self._send(200, {"ok": True})

    return Handler


def lan_address():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; this only picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="a MuJoCo Lindy on this PC instead of the robot")
    ap.add_argument("--net", default="127.0.0.1", help="network interface/IP for the Booster SDK (on Lindy)")
    ap.add_argument("--port", type=int, default=8080, help="web port (default 8080)")
    who = ap.add_mutually_exclusive_group()
    who.add_argument("--code", help="the 6-digit code the page asks for (default: a new random one)")
    who.add_argument("--no-code", action="store_true",
                     help="no code: anyone on the same Wi-Fi can open the page and drive Lindy, as with Booster's app")
    args = ap.parse_args(raw)

    if args.sim:
        sim_python = runs._venv_python("sim-venv")
        if Path(sys.prefix).resolve() != (runs.EXTERNAL / "sim-venv").resolve():
            if not sim_python.exists():
                print("Set up first:  python training/setup_env.py sim")
                return 1
            return subprocess.call([str(sim_python), str(Path(__file__).resolve()), *raw])
        robot = robots.SimLindy()
    else:
        robot = robots.RealLindy(args.net)

    code = None if args.no_code else args.code or "%06d" % secrets.randbelow(10 ** 6)
    app = App(robot, args.sim)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(app, code))
    print("Lindy app (%s) running." % ("MuJoCo simulator" if args.sim else "real robot"))
    print("On your phone (same Wi-Fi), open:  http://%s:%d   %s" % (
        lan_address(), args.port, "no code: anyone on this Wi-Fi can drive Lindy" if code is None else "code: " + code))
    print("Ctrl-C here stops the app.")
    for name in ("SIGHUP", "SIGTERM"):  # a lost SSH connection or a plain kill: also stop the running program
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.default_int_handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if app.run is not None:
            app.run.stop()
        server.server_close()
        robot.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

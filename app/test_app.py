"""Tests for the control app. The real-robot side runs against a fake Booster SDK; the simulator against MuJoCo.

    python -m unittest app/test_app.py                          # no simulator needed (sim tests skip)
    external/sim-venv/bin/python -m unittest app/test_app.py    # everything
"""
import importlib.util
import io
import sys
import tempfile
import textwrap
import threading
import time
import types
import json
import unittest
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lindy_app  # noqa: E402
import robots  # noqa: E402
import runs  # noqa: E402
import wifi  # noqa: E402


class FakeSdk:
    """The parts of booster_robotics_sdk_python 1.6.x the app uses. Calls return None and raise on failure."""

    def __init__(self):
        sdk = self
        self.calls = []
        self.fail = {}  # method name -> exception to raise
        enum = lambda *names: types.SimpleNamespace(**{n: types.SimpleNamespace(name=n) for n in names})  # noqa: E731
        self.RobotMode = enum("kDamping", "kPrepare", "kWalking", "kCustom")
        self.HandAction = enum("kHandOpen", "kHandClose")
        self.DanceId = enum(*robots.DANCES.values())
        self.subscribers, self.topics = {}, {}

        class ChannelFactory:
            @staticmethod
            def Instance():
                return types.SimpleNamespace(Init=lambda domain, net: None)

        class B1LocoClient:
            def Init(self):
                pass

            def __getattr__(self, name):
                def call(*args):
                    sdk.calls.append((name,) + args)
                    if name in sdk.fail:
                        raise sdk.fail[name]
                    if name == "GetRobotInfo":
                        return types.SimpleNamespace(name="Lindy", version="1.7.2")
                    if name == "GetStatus":
                        return types.SimpleNamespace(current_mode=sdk.RobotMode.kWalking,
                                                     current_body_control=types.SimpleNamespace(name="kHumanlikeGait"),
                                                     current_actions=[])
                return call

        def subscriber(key):
            class Sub:
                def __init__(self, cb, topic=None):
                    sdk.subscribers[key] = cb
                    sdk.topics[key] = topic

                def InitChannel(self):
                    pass

                def CloseChannel(self):
                    pass
            return Sub

        self.ChannelFactory, self.B1LocoClient = ChannelFactory, B1LocoClient
        self.B1LowStateSubscriber = subscriber("low")
        self.B1BatteryStateSubscriber = subscriber("battery")
        self.CompressedImageSubscriber = subscriber("camera")


class RealLindyTest(unittest.TestCase):
    def setUp(self):
        self.sdk = FakeSdk()
        self.robot = robots.RealLindy(sdk=self.sdk)
        self.sdk.calls.clear()

    def test_modes_map_to_robot_mode(self):
        self.robot.set_mode("walking")
        self.robot.set_mode("damping")
        self.assertEqual([c[1].name for c in self.sdk.calls], ["kWalking", "kDamping"])
        with self.assertRaises(robots.RobotError):
            self.robot.set_mode("soccer")

    def test_move_and_head_are_clamped(self):
        self.robot.move(9, -9, 9)  # the hard caps; the phone's top speed is applied by the app
        self.robot.head(5, -5)
        self.assertEqual(self.sdk.calls[0], ("Move", robots.MAX_VX, -robots.MAX_VY, robots.MAX_VYAW))
        self.assertEqual(self.sdk.calls[1], ("RotateHead", robots.HEAD_PITCH[1], robots.HEAD_YAW[0]))

    def test_actions(self):
        for a in ("wave_start", "wave_stop", "handshake_start", "get_up", "lie_down", "dance_nezha"):
            self.robot.action(a)
        self.assertEqual([(c[0], getattr(c[1], "name", None) if len(c) > 1 else None) for c in self.sdk.calls], [
            ("WaveHand", "kHandOpen"), ("WaveHand", "kHandClose"), ("Handshake", "kHandOpen"),
            ("GetUp", None), ("LieDown", None), ("Dance", "kNezha")])

    def test_refusal_becomes_robot_error(self):
        self.sdk.fail["ChangeMode"] = RuntimeError("state transition failed")
        with self.assertRaisesRegex(robots.RobotError, "state transition failed"):
            self.robot.set_mode("walking")

    def test_state(self):
        imu = types.SimpleNamespace(rpy=[0.1, -0.2, 0.0])
        motors = [types.SimpleNamespace(q=0.1 * i, temperature=40 + i, tau_est=1.0) for i in range(23)]
        self.sdk.subscribers["low"](types.SimpleNamespace(imu_state=imu, motor_state_serial=motors))
        self.sdk.subscribers["battery"](types.SimpleNamespace(soc=81.0, voltage=47.9, current=3.2))
        s = self.robot.state()
        self.assertEqual((s["mode"], s["battery"], s["current"], s["roll"], s["pitch"], s["max_temp"]),
                         ("walking", 81.0, 3.2, 0.1, -0.2, 62))
        self.assertEqual(s["name"], "Lindy")
        self.assertEqual(s["joints"][3], {"name": "L shoulder roll", "q": 0.1 * 3, "temp": 43, "torque": 1.0})
        self.assertEqual(s["joints"][-1]["name"], "R ankle roll")

    def test_camera(self):
        self.assertEqual(self.sdk.topics["camera"], robots.CAMERA_TOPIC)
        self.assertIsNone(self.robot.frame())
        self.sdk.subscribers["camera"](types.SimpleNamespace(format="rgb8; jpeg compressed bgr8", data=[255, 216, 1]))
        self.assertEqual(self.robot.frame(), bytes([255, 216, 1]))


class FakeRobot:
    def __init__(self):
        self.calls = []

    def move(self, *v):
        self.calls.append(("move",) + v)

    def estop(self):
        self.calls.append(("estop",))

    def set_mode(self, m):
        self.calls.append(("mode", m))


class FakeRun:
    def __init__(self, log):
        self.log, self.running, self.kind = log, True, "motion"

    def stop(self):
        self.log.append(("run_stop",))

    def kill(self):
        self.log.append(("run_kill",))
        self.running = False


class AppTest(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()
        self.app = lindy_app.App(self.robot, sim=False)

    def test_top_speed(self):
        self.app.speed(0.2, 0.1, 0.4)
        self.app.move(1.0, -1.0, 1.0)  # full joystick
        self.assertEqual(self.robot.calls[0], ("move", 0.2, -0.1, 0.4))
        with self.assertRaises(robots.RobotError):
            self.app.speed(2.0, 0.1, 0.4)

    def test_walking_stops_when_the_phone_goes_quiet(self):
        self.app.move(0.3, 0.0, 0.0)
        time.sleep(lindy_app.MOVE_TIMEOUT + 0.2)
        self.assertEqual(self.robot.calls, [("move", 0.3, 0.0, 0.0), ("move", 0.0, 0.0, 0.0)])

    def test_walking_stop_is_retried_until_lindy_takes_it(self):
        fails, move = [1, 1], self.robot.move

        def flaky(*v):
            move(*v)
            if not any(v) and fails:
                fails.pop()
                raise robots.RobotError("timeout")
        self.robot.move = flaky
        self.app.move(0.3, 0.0, 0.0)
        time.sleep(lindy_app.MOVE_TIMEOUT + 0.5)
        self.assertEqual(self.robot.calls, [("move", 0.3, 0.0, 0.0)] + [("move", 0.0, 0.0, 0.0)] * 3)

    def test_walking_stops_when_the_answer_to_move_is_lost(self):
        move = self.robot.move

        def lost(*v):
            move(*v)
            if any(v):
                raise robots.RobotError("timeout")
        self.robot.move = lost
        with self.assertRaises(robots.RobotError):
            self.app.move(0.3, 0.0, 0.0)
        time.sleep(lindy_app.MOVE_TIMEOUT + 0.2)
        self.assertEqual(self.robot.calls[-1], ("move", 0.0, 0.0, 0.0))

    def test_two_quick_starts_run_one_program(self):
        self.robot.state = lambda: time.sleep(0.2) or {"version": "1.6.2"}
        started, refused = [], []

        def fake_run(*a):
            started.append(a)
            return FakeRun([])

        def tap():
            try:
                self.app.start("motion", None, 5, True)
            except robots.RobotError as e:
                refused.append(str(e))
        with mock.patch.object(runs, "Run", fake_run):
            taps = [threading.Thread(target=tap) for _ in range(2)]
            for t in taps:
                t.start()
            for t in taps:
                t.join()
        self.assertEqual((len(started), len(refused)), (1, 1))

    @unittest.skipIf(sys.platform == "win32", "programs run on Lindy (Linux)")
    def test_estop_keeps_lindy_in_damping(self):
        """The real Runner (lindy_sdk_deploy.py) in its own process, holding Lindy when STOP is pressed."""
        modes = Path(tempfile.mkdtemp()) / "modes"
        script = textwrap.dedent("""
            import subprocess, sys
            from types import SimpleNamespace as NS
            sys.path.insert(0, %r)
            import lindy_sdk_deploy as dep
            subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3); open(%r, 'a').write('child ')"])

            class Lindy:
                def read(self): return ([0.0] * 23, [0.0] * 23, [0.0] * 23, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), 0.0
                def set_target(self, *a): pass
                def start_sending(self): pass
                def stop_sending(self): pass
                def change_mode(self, name):
                    open(%r, "a").write(name + " ")
                    return True
            pose = NS(joint_pos=[0.0] * 23, stiffness=[1.0] * 23, damping=[1.0] * 23)
            c = NS(robot=NS(cfg=NS(prepare_state=pose)), is_running=False)
            dep.Runner(Lindy(), c, sys.stdin, hold_only=30, go=True).run()
        """) % (str(HERE.parent / "training"), str(modes), str(modes))

        def damping():
            with open(modes, "a") as f:
                f.write("Damping ")
        self.robot.estop = damping
        self.app.run = runs.Run("motion", [sys.executable, "-c", script], HERE, logs=modes.parent)
        deadline = time.monotonic() + 20
        while "holding" not in self.app.run.state()["output"] and time.monotonic() < deadline:
            time.sleep(0.05)
        self.app.estop()
        self.assertFalse(self.app.run.running)
        time.sleep(3.5)  # its child program is dead too
        self.assertEqual(modes.read_text().split(), ["Custom", "Damping", "Damping"])

    def test_a_running_program_owns_the_robot(self):
        self.app.run = FakeRun(self.robot.calls)
        for fn in (lambda: self.app.mode("walking"), lambda: self.app.move(0.2, 0, 0),
                   lambda: self.app.start("motion", None, 5, True)):
            with self.assertRaises(robots.RobotError):
                fn()
        self.app.estop()
        self.assertEqual(self.robot.calls, [("estop",), ("run_kill",), ("estop",)])  # Damping, kill, Damping again

    def test_real_runs_need_the_safety_box(self):
        with self.assertRaisesRegex(robots.RobotError, "safety box"):
            self.app.start("motion", None, 5, False)
        with self.assertRaisesRegex(robots.RobotError, "unknown policy"):
            self.app.start("motion", "/tmp/not-a-policy", 5, True)


class ClaudeTest(unittest.TestCase):
    """Requests from Claude (lindy_mcp.py) over HTTP, against the real handler."""

    def setUp(self):
        from http.server import ThreadingHTTPServer
        self.robot = FakeRobot()
        self.app = lindy_app.App(self.robot, sim=False)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), lindy_app.make_handler(self.app, "111111"))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.shutdown)
        import lindy_client
        self.claude = lindy_client.Lindy("http://127.0.0.1:%d" % self.server.server_port, "111111")

    def post(self, path, body):
        try:
            self.claude.post(path, body)
            return None
        except Exception as e:
            return str(e)

    def test_needs_a_person_to_allow_driving_on_the_robot(self):
        self.assertIn("Let Claude drive", self.post("/api/mode", {"mode": "walking"}))
        self.assertIsNone(self.post("/api/estop", {}))  # STOP always works
        self.app.allow_claude(True)
        self.assertIsNone(self.post("/api/mode", {"mode": "walking"}))
        self.assertEqual(self.robot.calls[0], ("estop",))
        self.assertEqual(self.robot.calls[-1], ("mode", "walking"))

    def test_code(self):
        import lindy_client
        wrong = lindy_client.Lindy("http://127.0.0.1:%d" % self.server.server_port, "000000")
        with self.assertRaisesRegex(lindy_client.AppError, "wrong code"):
            wrong.get("/api/state")

    def test_no_code(self):
        from http.server import ThreadingHTTPServer
        import lindy_client
        server = ThreadingHTTPServer(("127.0.0.1", 0), lindy_app.make_handler(self.app, None))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.assertIsInstance(lindy_client.Lindy("http://127.0.0.1:%d" % server.server_port, "").get("/api/policies"), list)

    def test_both_pages(self):
        from urllib.request import urlopen
        base = "http://127.0.0.1:%d" % self.server.server_port
        self.assertIn(b"<html", urlopen(base + "/").read())
        self.assertIn(b"Follow me", urlopen(base + "/v2").read())

    def test_never_for_claude(self):
        self.app.allow_claude(True)
        for path, body in (("/api/claude", {"allowed": True}), ("/api/wifi/connect", {"ssid": "x"})):
            self.assertIn("only a person", self.post(path, body))
        # the safety box is a person's word: Claude's "confirmed" is dropped
        self.assertIn("safety box", self.post("/api/run/start", {"kind": "motion", "seconds": 5, "confirmed": True}))


class CollectTest(unittest.TestCase):
    def test_records_to_csv_and_summarizes(self):
        import csv
        import lindy_client

        class FakeLindy:
            n = 0

            def get(self, path):
                FakeLindy.n += 1
                joints = [{"name": n, "q": 0.1 * FakeLindy.n if n == "L knee" else 0.0, "torque": 1.0, "temp": 40}
                          for n in robots.JOINTS]
                return {"robot": {"mode": "walking", "battery": 80.0, "voltage": 47.0, "current": 2.0,
                                  "roll": 0.0, "pitch": 0.01 * FakeLindy.n, "max_temp": 40, "joints": joints}}

        path = Path(tempfile.mkdtemp()) / "rec.csv"
        text = lindy_client.collect(FakeLindy(), 0.25, 0.05, path)
        rows = list(csv.DictReader(open(path)))
        self.assertGreaterEqual(len(rows), 3)
        self.assertIn("L knee deg", rows[0])
        self.assertIn("L knee deg: min", text)
        self.assertIn("modes seen: walking", text)
        self.assertIn("battery 80", text)  # unchanged values are listed once


class LauncherSettingsTest(unittest.TestCase):
    def test_code_is_random_and_a_chosen_one_is_kept(self):
        for name in ("tkinter", "tkinter.messagebox", "tkinter.ttk"):
            sys.modules.setdefault(name, types.SimpleNamespace(messagebox=None, ttk=None))
        import lindy_launcher as launcher
        f = Path(tempfile.mkdtemp()) / "settings.json"
        with mock.patch.object(launcher, "SETTINGS", f):
            self.assertRegex(launcher.load_settings()["code"], r"^\d{6}$")
            self.assertNotEqual(launcher.load_settings()["code"], launcher.load_settings()["code"])
            f.write_text(json.dumps({"code": "123456", "ip": "10.0.0.2"}))  # the old public default
            s = launcher.load_settings()
            self.assertNotEqual(s["code"], "123456")
            self.assertEqual(s["ip"], "10.0.0.2")
            for code in ("246810", ""):  # empty: the person chose no code
                f.write_text(json.dumps({"code": code}))
                self.assertEqual(launcher.load_settings()["code"], code)


class AutostartTest(unittest.TestCase):
    """The launcher's 'Start on power-on': its crontab line goes in once and comes out again (fake crontab)."""

    @unittest.skipIf(sys.platform == "win32", "runs Lindy's (Linux) shell commands")
    def test_on_twice_then_off(self):
        import os
        import subprocess
        sys.modules.setdefault("tkinter", types.SimpleNamespace(messagebox=None, ttk=None))
        sys.modules.setdefault("tkinter.messagebox", types.SimpleNamespace())
        sys.modules.setdefault("tkinter.ttk", types.SimpleNamespace())
        import lindy_launcher as launcher
        d = Path(tempfile.mkdtemp())
        tab = d / "tab"
        tab.write_text("0 3 * * * backup.sh\n")
        fake = d / "crontab"
        fake.write_text('#!/bin/bash\nif [ "$1" = "-l" ]; then cat %s; else t=$(cat); printf "%%s\\n" "$t" > %s; fi\n'
                        % (tab, tab))  # as crontab: reads all of stdin, then installs it
        fake.chmod(0o755)
        env = dict(os.environ, PATH="%s:%s" % (d, os.environ["PATH"]))
        sh = lambda c: subprocess.run(["bash", "-c", c], env=env).returncode  # noqa: E731
        self.assertNotEqual(sh(launcher.AUTOSTART_IS_ON), 0)
        sh(launcher.autostart_on_command())
        sh(launcher.autostart_on_command())
        self.assertEqual(sh(launcher.AUTOSTART_IS_ON), 0)
        lines = tab.read_text().splitlines()
        self.assertEqual(lines[0], "0 3 * * * backup.sh")  # the robot's own lines stay
        self.assertEqual(sum("@reboot bash ~/lindy/autostart.sh" in x for x in lines), 1)
        sh(launcher.AUTOSTART_OFF)
        self.assertEqual(tab.read_text().splitlines(), ["0 3 * * * backup.sh"])
        script = launcher.autostart_script("246810")
        self.assertIn("app/lindy_app.py --code 246810", script)
        self.assertIn(launcher.ROS_SETUP, script)
        self.assertIn("--no-code", launcher.autostart_script(""))


class CommandTest(unittest.TestCase):
    def test_commands(self):
        argv, _, answers = runs.command("motion", "/p/boxing", 5, sim=False, firmware="1.8.1.2-release")
        self.assertEqual(argv[1:], [str(runs.TRAINING / "lindy_deploy.py"), "/p/boxing", "--seconds", "5"])
        self.assertEqual(answers, ["yes"])
        for old in ("v1.6.2.2", "1.7.1", None, "unknown"):  # booster_deploy needs 1.7.2: Booster's SDK instead
            argv, _, answers = runs.command("motion", "/p/boxing", 5, sim=False, firmware=old)
            self.assertEqual(argv[1:], [str(runs.TRAINING / "lindy_sdk_deploy.py"), "/p/boxing", "--seconds", "5",
                                        "--go"], old)
            self.assertEqual(answers, [])  # one press: no yes, x or r
        self.assertIn("robot-venv", argv[0])  # the venv python itself: Ctrl-C reaches booster_deploy directly
        argv, _, _ = runs.command("live", "/p/general", None, sim=True)
        self.assertEqual(argv[1:], [str(runs.TRAINING / "lindy_live.py"), "/p/general", "--sim"])
        argv, _, answers = runs.command("live", "/p/general", 10, sim=False, firmware="v1.6.2.2")
        self.assertEqual(argv[1:], [str(runs.TRAINING / "lindy_live_run.py"), "/p/general", "--seconds", "10", "--go",
                                    "--status", str(runs.LIVE_STATUS)])
        self.assertEqual(answers, [])
        argv, _, answers = runs.command("live", "/p/general", 10, sim=False, firmware="v1.6.2.2", hands=True)
        self.assertEqual(argv[1:3], [str(runs.TRAINING / "lindy_follow_hands.py"), "/p/general"])
        self.assertEqual(argv[-4:], ["--left", runs.HANDS["left"], "--right", runs.HANDS["right"]])
        with self.assertRaises(ValueError):
            runs.command("live", "/p/general", 10, sim=True, hands=True)
        argv, _, answers = runs.command("live", "/p/general", None, sim=False, firmware="1.8.1.2")
        self.assertEqual(argv[1:], [str(runs.TRAINING / "lindy_live.py"), "/p/general"])
        argv, _, answers = runs.command("arms", None, None, sim=False)
        self.assertEqual(argv[1:], ["-m", "inspire_hand_ros2.t1_arm_follow", "follow", "--yes"])
        with self.assertRaises(ValueError):
            runs.command("live", None, None, sim=False)


class SuitCheckTest(unittest.TestCase):
    def test_counts_frames_and_names_the_actor(self):
        import socket
        import suit
        port = 14977
        stop = threading.Event()

        def send():
            out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            packet = json.dumps({"scene": {"actors": [{"name": "Mike", "body": {}}]}}).encode()
            while not stop.is_set():
                out.sendto(packet, ("127.0.0.1", port))
                time.sleep(0.01)
            out.close()
        threading.Thread(target=send, daemon=True).start()
        try:
            got = suit.check(port, 0.5)
        finally:
            stop.set()
        self.assertGreater(got["frames"], 10)
        self.assertEqual(got["actors"], ["Mike"])
        self.assertEqual(got["senders"], ["127.0.0.1"])
        self.assertEqual(suit.check(port, 0.2)["frames"], 0)


class RunTest(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "programs get a terminal on Lindy (Linux) only")
    def test_single_keys_reach_a_program_reading_its_terminal(self):
        # booster_deploy's keyboard: only when stdin is a tty, cbreak mode, one key at a time (x, then r)
        script = textwrap.dedent("""
            import os, select, sys, tty
            print("tty", sys.stdin.isatty(), flush=True)
            print("got", input(), flush=True)
            tty.setcbreak(sys.stdin.fileno())  # TCSAFLUSH: keys sent before this are dropped
            print("ready", flush=True)
            keys = ""
            while len(keys.split()) < 2:
                if not select.select([sys.stdin], [], [], 5)[0]:
                    break
                keys += os.read(sys.stdin.fileno(), 1).decode()  # unbuffered: select() sees the rest
            print("keys", keys.split(), flush=True)
        """)
        r = runs.Run("motion", [sys.executable, "-c", script], HERE, ["yes"], logs=Path(tempfile.mkdtemp()))
        deadline = time.monotonic() + 5
        while "\nready\n" not in r.state()["output"] and time.monotonic() < deadline:
            time.sleep(0.05)
        r.send("x")
        r.send("r")
        r.proc.wait(5)
        time.sleep(0.2)
        out = r.state()["output"]
        self.assertIn("tty True", out)
        self.assertIn("keys ['x', 'r']", out)
        self.assertNotIn("\r\n", out)

    def test_answers_prompts_and_stops_with_ctrl_c(self):
        script = textwrap.dedent("""
            import time
            print("Type 'yes' to continue: ", end="", flush=True)
            print("got", input())
            try:
                while True:
                    time.sleep(0.05)
            except KeyboardInterrupt:
                print("handing Lindy back")
        """)
        logs = Path(tempfile.mkdtemp())
        r = runs.Run("motion", [sys.executable, "-c", script], HERE, ["yes"], logs=logs)
        deadline = time.monotonic() + 5
        while "got yes" not in r.state()["output"] and time.monotonic() < deadline:
            time.sleep(0.05)
        r.stop()
        r.proc.wait(5)
        time.sleep(0.2)
        out = r.state()["output"]
        self.assertIn("got yes", out)
        self.assertIn("handing Lindy back", out)
        self.assertFalse(r.running)
        self.assertIn("got yes", r.log_file.read_text())
        with zipfile.ZipFile(io.BytesIO(runs.logs_zip(logs))) as z:
            self.assertEqual(z.namelist(), [r.log_file.name])


class WifiTest(unittest.TestCase):
    def test_networks_strongest_first_connected_on_top(self):
        out = "\n".join([" :Lab\\:5G:70:WPA2", "*:Home:40:WPA2", " :Home:35:WPA2", " :Cafe:90:", " ::20:WPA2"])
        with mock.patch.object(wifi.subprocess, "run", return_value=types.SimpleNamespace(returncode=0, stdout=out, stderr="")):
            nets = wifi.networks()
        self.assertEqual([(n["ssid"], n["signal"], n["secured"], n["connected"]) for n in nets],
                         [("Home", 40, True, True), ("Cafe", 90, False, False), ("Lab:5G", 70, True, False)])

    def test_connect_and_errors(self):
        ok = types.SimpleNamespace(returncode=0, stdout="", stderr="")
        with mock.patch.object(wifi.subprocess, "run", return_value=ok) as run:
            wifi.connect("Home", "secret")
        self.assertEqual(run.call_args[0][0], ["nmcli", "dev", "wifi", "connect", "Home", "password", "secret"])
        bad = types.SimpleNamespace(returncode=4, stdout="", stderr="Error: Secrets were required")
        with mock.patch.object(wifi.subprocess, "run", return_value=bad):
            with self.assertRaisesRegex(wifi.WifiError, "Secrets"):
                wifi.connect("Home", "wrong")

    def test_simulator_has_no_wifi(self):
        app = lindy_app.App(FakeRobot(), sim=True)
        with self.assertRaisesRegex(robots.RobotError, "real Lindy"):
            app.wifi_networks()


HAS_SIM = importlib.util.find_spec("mujoco") is not None and importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_SIM, "needs the simulator: run with external/sim-venv's python")
class SimLindyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        start = threading.Thread.start
        threading.Thread.start = lambda self: None  # no real-time loop: the test steps the simulation itself
        try:
            cls.robot = robots.SimLindy(render=False)
        finally:
            threading.Thread.start = start

    def setUp(self):
        self.robot.reset()

    def steps(self, n):
        for _ in range(n):
            self.robot.step()

    def test_walks_where_the_joystick_says(self):
        self.robot.set_mode("walking")
        self.robot.move(0.5, 0.0, 0.0)
        self.steps(250)
        s = self.robot.state()
        self.assertGreater(s["position"][0], 1.0)
        self.assertFalse(s["fallen"])

    def test_walking_needs_walking_mode(self):
        with self.assertRaises(robots.RobotError):
            self.robot.move(0.5, 0.0, 0.0)

    def test_head_follows(self):
        self.robot.head(0.3, 0.8)
        self.steps(50)
        yaw, pitch = self.robot.active.mj_data.qpos[7:9]
        self.assertAlmostEqual(yaw, 0.8, delta=0.1)
        self.assertAlmostEqual(pitch, 0.3, delta=0.15)

    def test_estop_goes_limp_and_needs_reset(self):
        self.robot.estop()
        self.steps(150)
        self.assertTrue(self.robot.state()["fallen"])
        with self.assertRaises(robots.RobotError):
            self.robot.set_mode("prepare")

    def test_plays_a_motion_then_walks_again(self):
        self.robot.play(None, 2.0)
        self.assertEqual(self.robot.state()["mode"], "custom")
        self.steps(250)
        s = self.robot.state()
        self.assertEqual((s["mode"], s["playing"], s["fallen"]), ("walking", None, False))
        self.assertIn("finished", s["message"])

    def test_firmware_moves_are_refused(self):
        with self.assertRaisesRegex(robots.RobotError, "only works on the robot"):
            self.robot.action("wave_start")


if __name__ == "__main__":
    unittest.main()

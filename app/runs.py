"""Our trained policies, and running our robot programs (lindy_deploy, lindy_live, t1_arm_follow) from the app.

A run is the program itself, started with the right Python, its output kept for the phone and its
questions answered from the phone. Its own safety checks all stay in force: the app adds nothing
to them and skips none (a policy without a passing check is refused by the program, not here).
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO / "training"
POLICIES = TRAINING / "policies"
EXTERNAL = REPO / "external"
LOGS = Path(__file__).resolve().parent / "logs"  # every run's output, one file per run
LIVE_STATUS = LOGS / "live_status.json"  # lindy_live_run.py's live numbers (suit, tilt, safety) for the page
KINDS = ("motion", "live", "arms")
HANDS = {"left": "serial:/dev/ttyUSB0", "right": "modbus:192.168.11.210"}  # Mike's build (2026-12-05)
OUTPUT_CHARS = 20000


def _passed(folder, name):
    f = folder / name
    if not f.is_file():
        return None
    return bool(json.loads(f.read_text()).get("passed"))


def list_policies(root=POLICIES):
    """Every policy folder, its kind (motion: plays motion.npz; follow: follows the suit), whether it passed the motion check and the live-follow check (None = not run)."""
    out = []
    if root.is_dir():
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            if any(folder.glob("*.pt")) or any(folder.glob("*.onnx")):
                out.append({"name": folder.name, "folder": str(folder),
                            "kind": "motion" if (folder / "motion.npz").is_file() else "follow",
                            "motion_check": _passed(folder, "check.json"),
                            "live_check": _passed(folder, "follow_check.json")})
    return out


def _venv_python(name):
    venv = EXTERNAL / name
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def old_firmware(version):
    """True if Lindy's firmware is older than 1.7.2 (or unknown): booster_deploy needs 1.7.2, so use the SDK deploy."""
    try:
        return tuple(int(x) for x in str(version).replace("v", "").split("-")[0].split(".")[:3]) < (1, 7, 2)
    except ValueError:
        return True


def command(kind, policy, seconds, sim, firmware=None, hands=False):
    """(argv, cwd, answers) for a run. answers go to the program's prompts, in order, at start.
    hands: Follow me also drives the Inspire hands from the gloves (our SDK path only)."""
    if kind not in KINDS:
        raise ValueError("unknown run %r" % kind)
    secs = [] if seconds is None else ["--seconds", "%g" % seconds]
    if kind == "motion":
        if sim:
            raise ValueError("in the simulator, motions play inside the app")
        argv = [str(_venv_python("robot-venv"))] + ([policy] if policy else []) + secs
        if old_firmware(firmware):  # one press: the safety box is the yes, and no x / r keys
            return argv[:1] + [str(TRAINING / "lindy_sdk_deploy.py")] + argv[1:] + ["--go"], REPO, []
        return argv[:1] + [str(TRAINING / "lindy_deploy.py")] + argv[1:], REPO, ["yes"]
    if kind == "live":
        if not policy:
            raise ValueError("live follow needs a general policy")
        venv = "sim-venv" if sim else "robot-venv"
        if hands:
            if sim or not old_firmware(firmware):
                raise ValueError("hands follow only on the real Lindy, through our own runner (firmware < 1.7.2)")
            return ([str(_venv_python(venv)), str(TRAINING / "lindy_follow_hands.py"), policy] + secs
                    + ["--go", "--status", str(LIVE_STATUS), "--left", HANDS["left"], "--right", HANDS["right"]],
                    REPO, [])
        if not sim and old_firmware(firmware):  # lindy_live.py needs 1.7.2: our own SDK path, one press
            return ([str(_venv_python(venv)), str(TRAINING / "lindy_live_run.py"), policy] + secs
                    + ["--go", "--status", str(LIVE_STATUS)], REPO, [])
        argv = [str(_venv_python(venv)), str(TRAINING / "lindy_live.py"), policy] + (["--sim"] if sim else []) + secs
        return argv, REPO, ["yes"]
    # arms: the suit drives Lindy's arms; in the simulator, the arm viewer
    module = "inspire_hand_ros2.lindy_viewer" if sim else "inspire_hand_ros2.t1_arm_follow"
    argv = [sys.executable, "-m", module] + ([] if sim else ["follow", "--yes"])
    return argv, REPO / "inspire_hand_ros2", []


class Run:
    """One program running in the background. Output is kept; text can be sent to its prompts."""

    def __init__(self, kind, argv, cwd, answers=(), logs=LOGS):
        self.kind = kind
        self.argv = [str(a) for a in argv]
        self.output = ""
        self._lock = threading.Lock()
        logs.mkdir(parents=True, exist_ok=True)
        self.log_file = logs / ("%s_%s.log" % (time.strftime("%Y-%m-%d_%H-%M-%S"), kind))
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        self._tty = None
        if os.name == "nt":
            self.proc = subprocess.Popen(self.argv, cwd=str(cwd), env=env, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        else:
            # A terminal, not pipes: booster_deploy reads single keys (x = Custom mode, r = start) only from a tty,
            # and that is the way in when Lindy's remote doesn't reach the program.
            import pty
            self._tty, child = pty.openpty()
            # Its own session: kill() reaches its child programs too, and a hangup of the app's terminal doesn't
            # kill it before it has handed Lindy back.
            self.proc = subprocess.Popen(self.argv, cwd=str(cwd), env=env, stdin=child, stdout=child, stderr=child,
                                         start_new_session=True)
            os.close(child)
        self._append("$ %s\n" % " ".join(self.argv))
        threading.Thread(target=self._read, name="run_output", daemon=True).start()
        for a in answers:
            self.send(a)

    def _append(self, text):
        with self._lock:
            self.output = (self.output + text)[-OUTPUT_CHARS:]
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(text)

    def _read(self):
        while True:
            if self._tty is None:
                chunk = self.proc.stdout.read1(4096)
            else:
                try:
                    chunk = os.read(self._tty, 4096)
                except OSError:  # EIO: the program has exited and closed the terminal
                    chunk = b""
            if not chunk:
                break
            self._append(chunk.decode("utf-8", "replace").replace("\r\n", "\n"))
        self.proc.wait()
        if self._tty is not None:
            os.close(self._tty)
            self._tty = None
        self._append("\n[exited with code %d]\n" % self.proc.returncode)

    @property
    def running(self):
        return self.proc.poll() is None

    def send(self, text):
        """Type a line into the program (answers its input() prompts)."""
        if not self.running:
            return
        try:
            if self._tty is None:
                self.proc.stdin.write((text + "\n").encode())
                self.proc.stdin.flush()
            else:
                os.write(self._tty, (text + "\n").encode())
        except (BrokenPipeError, OSError, TypeError, AttributeError):
            pass

    def stop(self):
        """Ctrl-C: the program hands Lindy back its own way. A second stop kills it."""
        if not self.running:
            return
        if getattr(self, "_stopping", False):
            self.proc.kill()
            return
        self._stopping = True
        self.proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)

    def kill(self):
        """End the program and its child programs now, with no hand-back (E-STOP). Returns once it is dead."""
        if os.name == "nt":
            self.proc.kill()
        else:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:  # it just exited by itself
                pass
        self.proc.wait(5)

    def state(self):
        with self._lock:
            return {"kind": self.kind, "running": self.running, "output": self.output,
                    "code": self.proc.returncode}


def live_status(path=LIVE_STATUS):
    """The latest live numbers from lindy_live_run.py, or None."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def logs_zip(logs=LOGS):
    """Every run's log, zipped, as bytes."""
    import io
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(logs.glob("*.log")) if logs.is_dir() else []:
            z.write(f, f.name)
    return buf.getvalue()

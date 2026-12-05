"""Let Claude drive Lindy: an MCP server (stdio) on top of the Lindy app.

Claude sees Lindy through numbers, after every move: mode, tilt, every joint's angle, and in the
simulator where Lindy stands. It drives through the same app as the phone, with the same safety:
STOP always works; everything else only while a person has ticked "Let Claude drive" on the app's
page (always on in the simulator). Claude can never tick that box, set Wi-Fi, or tick the safety box
that our programs need on the real robot.

    pip install mcp==2.3.0
    claude mcp add lindy -- python app/lindy_mcp.py --url http://LINDY_ADDRESS:8080 --code 123456

(For the simulator, start `python app/lindy_app.py --sim --code 123456` first and use http://localhost:8080.)
"""
import argparse
import math
import time
from pathlib import Path

import lindy_client
from lindy_client import describe

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

BOOSTER_SKILLS = ("wave_start", "wave_stop", "handshake_start", "handshake_stop", "get_up", "lie_down")
MAX_WALK_SECONDS = 5.0
RECORDINGS = Path(__file__).resolve().parent / "recordings"  # record()'s CSVs, on the machine running this
SEND_EVERY = 0.1  # s; the app stops walking 0.5 s after the last command
SETTLE = 0.3      # s to let Lindy react before reading it back


class Lindy(lindy_client.Lindy):
    """The app's API, with refusals turned into tool errors Claude can read."""

    def _call(self, path, body=None):
        try:
            return super()._call(path, body)
        except lindy_client.AppError as e:
            raise ToolError(str(e))


def make_server(lindy):
    server = MCPServer("lindy", instructions=(
        "Drive Lindy, a Booster T1 humanoid. Read Lindy with see() before acting. Walking needs Walking "
        "mode (from Prepare). Keep walks short and check see() between them. If Lindy tilts more than "
        "20 degrees or anything looks wrong, call stop()."))

    def after():
        time.sleep(SETTLE)
        return describe(lindy.get("/api/state"))

    @server.tool()
    def see() -> str:
        """Lindy now: mode, robot and firmware, battery, tilt, every joint angle (degrees), hottest joint and,
        in the simulator, its position. Reading needs no permission to drive."""
        return describe(lindy.get("/api/state"))

    @server.tool()
    def record(seconds: float, every: float = 0.1) -> str:
        """Collect Lindy's data: read it every `every` s (at least 0.05) for `seconds` s (at most 600) and
        save every reading (mode, battery, tilt, each joint's angle / torque / temperature) to a CSV.
        Returns min / mean / max of everything that changed. Reading needs no permission to drive."""
        if not 0 < seconds <= 600 or every < 0.05:
            raise ToolError("seconds must be in (0, 600] and every at least 0.05")
        RECORDINGS.mkdir(parents=True, exist_ok=True)
        path = RECORDINGS / ("lindy_%s.csv" % time.strftime("%Y-%m-%d_%H-%M-%S"))
        return lindy_client.collect(lindy, seconds, every, path)

    @server.tool()
    def set_mode(mode: str) -> str:
        """Change Booster's mode: damping (limp), prepare (stand), walking, or custom."""
        lindy.post("/api/mode", {"mode": mode})
        return after()

    @server.tool()
    def walk(forward: float, sideways: float, turn: float, seconds: float) -> str:
        """Walk for a few seconds, then stop. forward/sideways in m/s (+ = forward / left), turn in rad/s
        (+ = left). Speeds are capped by the top speeds set on the page; seconds at most 5."""
        if not 0 < seconds <= MAX_WALK_SECONDS:
            raise ToolError("seconds must be above 0 and at most %g" % MAX_WALK_SECONDS)
        end = time.monotonic() + seconds
        try:
            while time.monotonic() < end:
                lindy.post("/api/move", {"vx": forward, "vy": sideways, "vyaw": turn})
                time.sleep(SEND_EVERY)
        finally:
            lindy.post("/api/move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
        return after()

    @server.tool()
    def move_head(pitch_deg: float, yaw_deg: float) -> str:
        """Point the head, in degrees: yaw + = left (-75..75), pitch -20..55 (0 = straight ahead)."""
        lindy.post("/api/head", {"pitch": math.radians(pitch_deg), "yaw": math.radians(yaw_deg)})
        return after()

    @server.tool()
    def skills() -> str:
        """Skills Lindy can do: Booster's built-in moves (real robot only) and our trained motions."""
        state = lindy.get("/api/state")
        ours = ["t1_dance"] + [p["name"] for p in lindy.get("/api/policies")]
        lines = ["our trained motions: " + ", ".join(ours)]
        if not state["sim"]:
            lines.insert(0, "Booster built-in: " + ", ".join(BOOSTER_SKILLS + tuple("dance_" + d for d in state["dances"])))
            lines.append("On the real robot our trained motions need a person's safety check on the page.")
        return "\n".join(lines)

    @server.tool()
    def do_skill(name: str, seconds: float | None = None) -> str:
        """Do a skill from skills(). For our trained motions, seconds plays only the start."""
        if name in BOOSTER_SKILLS or name.startswith("dance_"):
            lindy.post("/api/action", {"action": name})
        else:
            folders = {p["name"]: p["folder"] for p in lindy.get("/api/policies")}
            if name != "t1_dance" and name not in folders:
                raise ToolError("no skill %r; see skills()" % name)
            lindy.post("/api/run/start", {"kind": "motion", "policy": folders.get(name), "seconds": seconds})
        return after()

    @server.tool()
    def reset_sim() -> str:
        """Simulator only: stand Lindy back up at the start, in Prepare mode."""
        lindy.post("/api/action", {"action": "reset"})
        return after()

    @server.tool()
    def stop() -> str:
        """EMERGENCY STOP: Damping mode at once (Lindy goes limp) and stop any running program."""
        lindy.post("/api/estop", {})
        return after()

    return server


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8080", help="the Lindy app's address")
    ap.add_argument("--code", default="", help="the app's 6-digit code (leave out if the app runs with --no-code)")
    args = ap.parse_args(argv)
    make_server(Lindy(args.url, args.code)).run("stdio")


if __name__ == "__main__":
    main()

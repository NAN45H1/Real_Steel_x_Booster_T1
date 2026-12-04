"""The Lindy app's HTTP API as Claude uses it, and Lindy's state as text. No MCP dependency (tests use it)."""
import json
import math
import urllib.error
import urllib.request


class AppError(Exception):
    """The app refused a request, or can't be reached. The message says why."""


class Lindy:
    """The Lindy app's HTTP API, as Claude."""

    def __init__(self, url, code):
        self.url, self.code = url.rstrip("/"), code

    def _call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method="GET" if body is None else "POST",
                                     headers={"X-Lindy-Code": self.code, "X-Lindy-Client": "claude",
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise AppError(json.loads(e.read()).get("error", str(e)))
        except urllib.error.URLError as e:
            raise AppError("can't reach the Lindy app at %s: %s" % (self.url, e.reason))

    def get(self, path):
        return self._call(path)

    def post(self, path, body):
        return self._call(path, body)


def describe(state):
    """Lindy as text: what Claude 'sees'."""
    r = state["robot"]
    deg = lambda v: "–" if v is None else "%.0f" % math.degrees(v)  # noqa: E731
    lines = ["Lindy (%s): mode %s" % ("simulator" if state["sim"] else "real robot", r["mode"])]
    if r.get("playing"):
        lines.append("playing: %s" % r["playing"]["name"])
    if r.get("message"):
        lines.append("last event: %s" % r["message"])
    lines.append("tilt: roll %s deg, pitch %s deg" % (deg(r["roll"]), deg(r["pitch"])))
    if r.get("position") is not None:
        lines.append("position: x %.2f m, y %.2f m; trunk height %.2f m%s" % (
            r["position"][0], r["position"][1], r["height"], " (FALLEN)" if r["fallen"] else ""))
    if r["battery"] is not None:
        lines.append("battery: %.0f%%, %.1f V" % (r["battery"], r["voltage"]))
    if r["error"]:
        lines.append("robot error: %s" % r["error"])
    if r["joints"]:
        lines.append("joints (deg): " + ", ".join("%s %s" % (j["name"], deg(j["q"])) for j in r["joints"]))
        if r["max_temp"] is not None:
            lines.append("hottest joint: %.0f C" % r["max_temp"])
    run = state["run"]
    if run is not None:
        lines.append("program %s: %s" % (run["kind"], "running" if run["running"] else "finished"))
    lines.append("Claude may drive: %s" % ("yes" if state["claude_allowed"] else "no (a person must allow it on the page)"))
    return "\n".join(lines)

"""The Lindy app's HTTP API as Claude uses it, and Lindy's state as text. No MCP dependency (tests use it)."""
import csv
import json
import math
import time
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
    if not state["sim"]:
        lines.append("robot: %s, firmware %s; body control %s; actions %s" % (
            r["name"], r["version"], r["body_control"], ", ".join(r["actions"] or []) or "none"))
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


def collect(lindy, seconds, every, csv_path):
    """Read Lindy every `every` s for `seconds` s into a CSV (one row per reading). Returns a text summary."""
    rows, t0 = [], time.monotonic()
    while time.monotonic() - t0 < seconds:
        r = lindy.get("/api/state")["robot"]
        row = {"t": round(time.monotonic() - t0, 2), "mode": r["mode"], "battery": r["battery"],
               "voltage": r["voltage"], "current": r["current"], "roll_deg": _deg(r["roll"]),
               "pitch_deg": _deg(r["pitch"]), "max_temp": r["max_temp"]}
        for j in r["joints"] or []:
            row[j["name"] + " deg"] = _deg(j["q"])
            row[j["name"] + " Nm"] = j["torque"]
            row[j["name"] + " C"] = j["temp"]
        rows.append(row)
        time.sleep(every)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return summarize(rows, csv_path)


def _deg(v):
    return None if v is None else round(math.degrees(v), 2)


def summarize(rows, csv_path):
    """min / mean / max of every number that changed, plus the modes seen."""
    lines = ["%d readings over %.1f s, saved to %s" % (len(rows), rows[-1]["t"], csv_path),
             "modes seen: " + ", ".join(dict.fromkeys(str(r["mode"]) for r in rows))]
    steady = []
    for key in rows[0]:
        if key in ("t", "mode"):
            continue
        vals = [r.get(key) for r in rows if isinstance(r.get(key), (int, float))]
        if not vals:
            continue
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-6:
            steady.append("%s %g" % (key, lo))
        else:
            lines.append("%s: min %g, mean %g, max %g" % (key, round(lo, 2), round(sum(vals) / len(vals), 2), round(hi, 2)))
    if steady:
        lines.append("unchanged: " + ", ".join(steady))
    return "\n".join(lines)

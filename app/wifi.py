"""Lindy's Wi-Fi, through NetworkManager's nmcli on Lindy (Ubuntu 22.04).

Booster's app sets Wi-Fi over Bluetooth with Booster's own private protocol. We do it from this app
instead, reached over Lindy's cable (192.168.10.x) or its hotspot. Connecting Lindy to another
network drops phones that reach the app over the old one: open the app again at Lindy's new address.
"""
import subprocess


class WifiError(Exception):
    pass


def _nmcli(*args, timeout=30):
    try:
        r = subprocess.run(["nmcli", *args], capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise WifiError("nmcli is not on this computer (NetworkManager is needed for Wi-Fi setup)")
    except subprocess.TimeoutExpired:
        raise WifiError("nmcli took longer than %d s" % timeout)
    if r.returncode != 0:
        raise WifiError((r.stderr or r.stdout).strip() or "nmcli failed (code %d)" % r.returncode)
    return r.stdout


def _split(line):
    """nmcli -t fields are ':'-separated, with ':' inside a value escaped as '\\:'."""
    fields, cur, i = [], "", 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line):
            cur += line[i + 1]
            i += 2
            continue
        if line[i] == ":":
            fields.append(cur)
            cur = ""
        else:
            cur += line[i]
        i += 1
    fields.append(cur)
    return fields


def networks():
    """Networks Lindy can see, strongest first: [{ssid, signal, secured, connected}]."""
    out = _nmcli("-t", "-f", "IN-USE,SSID,SIGNAL,SECURITY", "dev", "wifi", "list", "--rescan", "yes")
    best = {}
    for line in out.splitlines():
        in_use, ssid, signal, security = _split(line)
        if not ssid:
            continue
        n = {"ssid": ssid, "signal": int(signal or 0), "secured": security not in ("", "--"),
             "connected": in_use == "*"}
        if ssid not in best or n["signal"] > best[ssid]["signal"] or n["connected"]:
            best[ssid] = n
    return sorted(best.values(), key=lambda n: (not n["connected"], -n["signal"]))


def connect(ssid, password):
    if not ssid:
        raise WifiError("pick a network")
    args = ["dev", "wifi", "connect", ssid] + (["password", password] if password else [])
    _nmcli(*args, timeout=60)

"""Is the suit reaching Lindy? Listens on the suit port for a moment and says what arrives.

The suit stream is Rokoko Studio's Custom JSON stream, or training/rokoko_sdk_stream.py (Rokoko's Device SDK,
no Studio seat), sent to Lindy's address on UDP 14043. Only one program can listen on that port, so this
check runs only while Follow me is not running (the app refuses it otherwise).
"""
import json
import socket
import time

PORT = 14043
LISTEN = 1.5  # s


def check(port=PORT, seconds=LISTEN):
    """{"frames", "fps", "senders", "actors"} for what arrived on `port` in `seconds`."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("", port))
    except OSError as e:
        raise RuntimeError("the suit port %d is busy (%s): is something else listening?" % (port, e))
    sock.settimeout(0.1)
    frames, senders, actors = 0, set(), set()
    end = time.monotonic() + seconds
    try:
        while time.monotonic() < end:
            try:
                packet, (host, _) = sock.recvfrom(1 << 17)
            except socket.timeout:
                continue
            frames += 1
            senders.add(host)
            try:
                data = json.loads(packet)
                scene = data.get("scene", data)
                actors.update(a.get("name", "?") for a in scene.get("actors", []))
            except (ValueError, AttributeError):
                pass
    finally:
        sock.close()
    return {"frames": frames, "fps": frames / seconds, "senders": sorted(senders), "actors": sorted(actors),
            "port": port}

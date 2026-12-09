"""Lindy's two Inspire hands behind one small interface, each with a fake hand for testing.

    left  = Inspire RH56DFX     serial RS485, 115200 8N1, Inspire's own frame protocol (inspire_hand_ros2/rh56.py)
    right = Inspire RH56DTP-2R  Modbus TCP, 192.168.11.210:6000 by default, unit 1

Hand specs, as text (open_hand):
    serial:/dev/ttyUSB0     serial:COM5     modbus:192.168.11.210     modbus:192.168.11.210:6000
    fake-serial             fake-modbus     (a simulated hand behind the same protocol; fake-modbus runs a
                                             local Modbus TCP server, so the real client code is exercised)

Every hand has set_angles / set_speeds / set_forces (six values, order little, ring, middle, index,
thumb bend, thumb rotate; angles 0..1000 with 1000 = open, -1 = leave that finger), read_angles,
clear_errors, close.

RH56DTP-2R Modbus details (from github.com/rehawild/Inspire-RH56DTP-2R, after Inspire's RH56DFTP manual
PRJ-02-TS-U-010): register address = the same byte address as the serial protocol (ANGLE_SET 1486 etc.),
one int16 per register, function 0x03 to read, 0x10 to write; every write gets a reply that must be read.
Not yet tried on Mike's hand.
"""
import socket
import socketserver
import struct
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "inspire_hand_ros2"))
from inspire_hand_ros2 import rh56  # noqa: E402
from inspire_hand_ros2.sim import SimulatedHand  # noqa: E402

MODBUS_PORT = 6000
MODBUS_IP = "192.168.11.210"
READ_HOLDING, WRITE_MULTIPLE = 0x03, 0x10


class HandError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------- serial

class SerialHand:
    """RH56DFX on RS485: an rh56.RH56 (real port or SimulatedHand) with the common interface."""

    def __init__(self, hand):
        self.hand = hand

    def set_angles(self, v):
        self.hand.set_angles(v)

    def set_speeds(self, v):
        self.hand.set_speeds(v)

    def set_forces(self, v):
        self.hand.set_forces(v)

    def read_angles(self):
        return self.hand.read_angles()

    def clear_errors(self):
        self.hand.clear_errors()

    def close(self):
        self.hand.close()


# ------------------------------------------------------------------------------------------- modbus

class ModbusHand:
    """RH56DTP-2R over Modbus TCP. One request at a time; a failed request drops the connection."""

    def __init__(self, host=MODBUS_IP, port=MODBUS_PORT, unit=1, timeout=0.2):
        self.addr, self.unit, self.timeout = (host, port), unit, timeout
        self.sock = None
        self.tx = 0

    def _connect(self):
        if self.sock is None:
            self.sock = socket.create_connection(self.addr, timeout=self.timeout)
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def _recv(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise HandError("hand closed the connection")
            buf += chunk
        return buf

    def _request(self, function, payload):
        try:
            self._connect()
            self.tx = self.tx % 0xFFFF + 1
            self.sock.sendall(struct.pack(">HHHBB", self.tx, 0, len(payload) + 2, self.unit, function) + payload)
            _, proto, length, _ = struct.unpack(">HHHB", self._recv(7))
            pdu = self._recv(length - 1)  # tx id not checked: some hand firmware echoes a wrong one
        except (OSError, HandError) as e:
            self.close()
            raise HandError("Modbus %s:%d: %s" % (self.addr[0], self.addr[1], e)) from e
        if proto != 0 or pdu[0] != function:
            raise HandError("Modbus error reply %s" % pdu.hex())
        return pdu[1:]

    def read_shorts(self, address, count=6):
        data = self._request(READ_HOLDING, struct.pack(">HH", address, count))
        return list(struct.unpack(">%dh" % count, data[1:1 + 2 * count]))

    def write_shorts(self, address, values):
        self._request(WRITE_MULTIPLE, struct.pack(">HHB%dh" % len(values), address, len(values),
                                                  2 * len(values), *values))

    def set_angles(self, v):
        self.write_shorts(rh56.ANGLE_SET, rh56.clamp_angles(v))

    def set_speeds(self, v):
        self.write_shorts(rh56.SPEED_SET, rh56.clamp_speeds(v))

    def set_forces(self, v):
        self.write_shorts(rh56.FORCE_SET, rh56.clamp_forces(v))

    def read_angles(self):
        return self.read_shorts(rh56.ANGLE_ACT)

    def clear_errors(self):
        self.write_shorts(rh56.CLEAR_ERROR, [1])

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None


class FakeModbusHand:
    """A local Modbus TCP server in front of a SimulatedHand's registers (fingers move at the set speed)."""

    def __init__(self, host="127.0.0.1", port=0):
        self.sim = SimulatedHand()
        lock = threading.Lock()
        sim = self.sim

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                while True:
                    head = self.request.recv(7, socket.MSG_WAITALL)
                    if len(head) < 7:
                        return
                    tx, _, length, unit = struct.unpack(">HHHB", head)
                    pdu = self.request.recv(length - 1, socket.MSG_WAITALL)
                    with lock:
                        sim._step()
                        reply = _serve(sim, pdu)
                    self.request.sendall(struct.pack(">HHHB", tx, 0, len(reply) + 1, unit) + reply)

        self.server = socketserver.ThreadingTCPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _serve(sim, pdu):
    """One Modbus PDU against the simulated hand's byte registers (byte address = register address)."""
    function, address = pdu[0], struct.unpack(">H", pdu[1:3])[0]
    if function == READ_HOLDING:
        count = struct.unpack(">H", pdu[3:5])[0]
        words = struct.unpack("<%dh" % count, bytes(sim.regs[address:address + 2 * count]))
        return bytes([function, 2 * count]) + struct.pack(">%dh" % count, *words)
    if function == WRITE_MULTIPLE:
        count = struct.unpack(">H", pdu[3:5])[0]
        words = struct.unpack(">%dh" % count, pdu[6:6 + 2 * count])
        # The serial protocol's write path already handles ANGLE_SET targets and CLEAR_ERROR.
        payload = struct.pack("<%dh" % count, *words)
        if address == rh56.CLEAR_ERROR:
            payload = payload[:1]
        sim._handle(rh56.build_frame(sim.hand_id, rh56.CMD_WRITE, address, payload))
        return pdu[:5]
    return bytes([function | 0x80, 1])


# --------------------------------------------------------------------------------------------- open

def open_hand(spec):
    """A hand from a spec string (see the module docstring). Returns (hand, cleanup callable)."""
    kind, _, rest = spec.partition(":")
    if kind == "fake-serial":
        hand = SerialHand(rh56.RH56(SimulatedHand()))
        return hand, hand.close
    if kind == "fake-modbus":
        server = FakeModbusHand()
        hand = ModbusHand("127.0.0.1", server.port)
        return hand, lambda: (hand.close(), server.close())
    if kind == "serial" and rest:
        hand = SerialHand(rh56.RH56.open(rest))
        return hand, hand.close
    if kind == "modbus":
        host, _, port = (rest or MODBUS_IP).partition(":")
        hand = ModbusHand(host, int(port or MODBUS_PORT))
        return hand, hand.close
    raise ValueError("hand spec must be serial:<device>, modbus[:ip[:port]], fake-serial or fake-modbus; got %r" % spec)


def wait_until(hand, angles, timeout=3.0, tolerance=5):
    """Poll until every finger is within `tolerance` of `angles` (for tests and the bench check)."""
    deadline = time.monotonic() + timeout
    while True:
        now = hand.read_angles()
        if all(abs(a - b) <= tolerance for a, b in zip(now, angles)):
            return now
        if time.monotonic() > deadline:
            raise HandError("hand reached %s, wanted %s" % (now, angles))
        time.sleep(0.02)

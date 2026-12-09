"""Driver for Lindy's custom wrists: Ti5 Robot CRA joint modules on their own CAN bus (not Booster's motor bus).

Each wrist has two modules: the upper/small CRA-RI30-40-PRO (ratio 101, brake, dual encoder) and the lower/big
CRA-RI40-52-PRO. This file talks to them with Ti5's own "C1" CAN protocol (钛虎C1关节模组通讯使用说明, document
version 1.1.1, ti5robot.com; see README.md for what was read where, and what is still unverified).

    python ti5_wrist/ti5_wrist.py --bus fake selftest            # every safety path against simulated modules
    python ti5_wrist/ti5_wrist.py --bus fake status              # what `status` prints on the real bus
    python ti5_wrist/ti5_wrist.py --bus canalystii --channel 0 scan      # real modules (python-can), Mike present
    python ti5_wrist/ti5_wrist.py ... status
    python ti5_wrist/ti5_wrist.py ... jog left_wrist_upper 0.05          # +0.05 rad, ramped, then hold 2 s
    python ti5_wrist/ti5_wrist.py ... hold --seconds 10
    python ti5_wrist/ti5_wrist.py ... record-limit left_wrist_upper max  # store the current angle as a limit
    python ti5_wrist/ti5_wrist.py ... gains left_wrist_upper             # read the module's PID gains
    python ti5_wrist/ti5_wrist.py ... estop                              # disable every module (brakes close)

Safety, on by default (wrist_config.json; README.md's gantry procedure loosens them step by step):
  - soft limits per joint (default +-0.15 rad around zero until measured); targets outside are clamped, and a
    joint found outside its limits at start is not driven (unless --recover, which only lets it move back in);
  - target speed limit (default 0.5 rad/s) on top of the module's own speed limit;
  - start: read every joint, command where it already is, then ramp; never a jump;
  - module current limit set to a fraction of its absolute maximum (default 0.35);
  - e-stop (disable = 0x02; brakes close on modules that have one) on: Ctrl+C, any exception, a missing reply,
    an error bit, temperature over the limit, tracking error over the limit, bus voltage outside 20-52 V;
  - never sends the commands that can break a module: electrical angle (0x3A), factory reset (0x0D/0x0F),
    CAN id / bitrate (0x2E, 0x3F), flash save (0x0E) except `save-gains --write`.

Positions use the dual-encoder output (outer) encoder: 262144 counts per output turn (manual 7.5.1 and 0x9D).
Python 3.8+, standard library only; the real bus needs python-can (pip install python-can).
"""
import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "wrist_config.json"

# ---------------------------------------------------------------- protocol (manual chapter 7)
# Standard 11-bit frames, ID = the module's CAN id, both ways (manual 8.2's USB-CAN screenshot); 1 Mbit/s (1.2).
# Command byte first, then a little-endian int32 where there is one (7.1, 7.2).
BITRATE = 1_000_000
COUNTS_PER_TURN = 262144          # output encoder, dual-encoder modules (7.5.1: "262144 cnt = 360 deg"; 0x9D)
SPEED_UNIT_HZ = 0.01              # speed fields: 0.01 Hz = 0.01 rev/s of the MOTOR (high-speed) side (0x06)

# 1-byte reads: reply = command byte + int32 (5 bytes)
GET_MODE, GET_CURRENT, GET_SPEED, GET_TARGET_SPEED = 0x03, 0x04, 0x06, 0x07
GET_POSITION, GET_TARGET_POSITION, GET_ERRORS = 0x08, 0x09, 0x0A
GET_SPEED_P, GET_SPEED_I, GET_POS_P, GET_POS_D, GET_SPEED_D, GET_POS_I = 0x10, 0x11, 0x12, 0x13, 0x33, 0x34
GET_VOLTAGE, GET_MAX_SPEED, GET_MIN_SPEED, GET_MAX_POS, GET_MIN_POS = 0x14, 0x18, 0x19, 0x1A, 0x1B
GET_MOTOR_TEMP, GET_DRIVER_TEMP = 0x31, 0x32
GET_MAX_CURRENT, GET_MIN_CURRENT, GET_ABS_MAX_CURRENT = 0x35, 0x36, 0x37
GET_MODEL, GET_SW_VERSION, GET_HW_VERSION = 0x64, 0x65, 0x66
FEEDBACK = 0x41                   # 1 byte -> 8-byte reply: int16 current mA, int16 speed, int32 position
# no reply
DISABLE, CLEAR_ERRORS = 0x02, 0x0B
# 5-byte sets: command + int32, no reply
SET_MAX_CURRENT, SET_MIN_CURRENT, SET_MAX_SPEED, SET_MIN_SPEED = 0x20, 0x21, 0x24, 0x25
SET_MAX_POS, SET_MIN_POS = 0x26, 0x27
SET_SPEED_P, SET_SPEED_I, SET_POS_P, SET_POS_D = 0x29, 0x2A, 0x2B, 0x2D
SET_POSITION_LIMIT_ALL_MODES = 0x55   # 1 = position limits also in current and speed modes
# 5-byte sets with the 8-byte feedback reply
SET_POSITION_FB = 0x44            # position mode, target in counts (ignored if outside the module's limits)
SAVE_FLASH = 0x0E                 # only from save-gains --write
SET_COMM_LOSS = 0x59              # [0x59, CSP upload time u16, comm-loss time u16] -> 8-byte feedback (7.2).
                                  # UNVERIFIED: the time unit (ms assumed) and what a CSP upload time does on CAN
FORBIDDEN = {0x0D, 0x0F, 0x2E, 0x3A, 0x3F, 0x53, 0x70, 0x71, 0x87, 0x89, 0x8D, 0x91}   # see module docstring

ERROR_BITS = {0: "internal software error (e.g. flash write while running)", 1: "over-voltage", 2: "under-voltage",
              4: "start-up error", 5: "speed feedback error", 6: "over-current", 7: "software error",
              16: "encoder communication error", 17: "motor over-temperature", 18: "driver board over-temperature",
              19: "driver chip error / current overload", 20: "EtherCAT communication error",
              21: "position tracking error too large"}
MODES = {0: "stopped", 1: "profile position", 3: "profile speed", 4: "profile torque", 8: "position",
         9: "speed", 10: "current", 33: "force-position hybrid"}


def frame(cmd, value=None):
    """Command bytes: [cmd] or [cmd, int32 little-endian]."""
    if cmd in FORBIDDEN:
        raise ValueError("command 0x%02X is not allowed from this driver" % cmd)
    return bytes([cmd]) if value is None else bytes([cmd]) + struct.pack("<i", int(value))


def parse_int(data, cmd):
    """5-byte reply of a 1-byte read -> int32."""
    if len(data) != 5 or data[0] != cmd:
        raise ProtocolError("expected a 5-byte reply to 0x%02X, got %s" % (cmd, bytes(data).hex(" ")))
    return struct.unpack("<i", bytes(data[1:5]))[0]


def parse_feedback(data):
    """8-byte reply (0x41, 0x42-0x44) -> (current mA, motor speed in 0.01 Hz, position counts)."""
    if len(data) != 8:
        raise ProtocolError("expected an 8-byte feedback reply, got %s" % bytes(data).hex(" "))
    return struct.unpack("<hhi", bytes(data))


def errors_text(code):
    return ", ".join(ERROR_BITS.get(b, "bit %d" % b) for b in range(32) if code >> b & 1) or "none"


class ProtocolError(RuntimeError):
    pass


class EStop(RuntimeError):
    pass


# ---------------------------------------------------------------- buses

class CanBus:
    """A real CAN adapter through python-can (canalystii, pcan, slcan, gs_usb, socketcan, ...)."""

    def __init__(self, interface, channel, bitrate=BITRATE):
        try:
            import can
        except ImportError:
            raise SystemExit("the real bus needs python-can:  pip install python-can")
        self.can = can
        self.bus = can.Bus(interface=interface, channel=channel, bitrate=bitrate)

    def send(self, can_id, data):
        self.bus.send(self.can.Message(arbitration_id=can_id, data=data, is_extended_id=False))

    def recv(self, can_id, timeout):
        end = time.monotonic() + timeout
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return None
            m = self.bus.recv(left)
            if m is not None and m.arbitration_id == can_id and not m.is_extended_id:
                return bytes(m.data)

    def close(self):
        self.bus.shutdown()


class FakeModule:
    """One simulated module: answers like the manual says, with a position loop, limits, a brake and faults."""

    def __init__(self, can_id, ratio=101, abs_max_current=8000, gravity=0.0):
        self.id, self.ratio = can_id, ratio
        self.pos = 0.0                    # output angle, rad
        self.vel = 0.0                    # output speed, rad/s
        self.target = None                # counts, None = disabled
        self.mode = 0
        self.errors = 0
        self.voltage, self.motor_temp, self.driver_temp = 36, 30, 32
        self.abs_max_current = abs_max_current
        self.max_current, self.min_current = int(abs_max_current * 0.75), -int(abs_max_current * 0.75)
        self.max_speed, self.min_speed = 600 * ratio // 10, -600 * ratio // 10   # 0.01 Hz motor side
        self.max_pos, self.min_pos = 2 ** 31 - 1, -2 ** 31
        self.limit_all_modes = 0
        self.gains = {GET_SPEED_P: 300, GET_SPEED_I: 20, GET_POS_P: 120, GET_POS_D: 5, GET_SPEED_D: 0, GET_POS_I: 0}
        self.gravity = gravity            # N*m pulling the output towards -angle (a hand hanging off it)
        self.silent = False               # stops replying (a cut cable)
        self.blocked = False              # output can't move (hit a printed part)
        self.comm_loss_ms = 0             # 0x59: stop when no frame for this long (0 = off)
        self.last_rx = time.monotonic()
        self.current = 0.0
        self.log = []

    def counts(self):
        return int(round(self.pos / (2 * math.pi) * COUNTS_PER_TURN))

    def feedback(self):
        speed = int(round(self.vel / (2 * math.pi) * self.ratio / SPEED_UNIT_HZ))
        return struct.pack("<hhi", int(max(-32768, min(32767, self.current))), max(-32768, min(32767, speed)),
                           self.counts())

    def handle(self, data):
        """-> reply bytes or None."""
        if self.silent:          # the frame never arrives
            return None
        self.log.append(bytes(data))
        self.last_rx = time.monotonic()
        cmd = data[0]
        if cmd == SET_COMM_LOSS and len(data) == 5:
            self.comm_loss_ms = struct.unpack("<H", bytes(data[3:5]))[0]
            return self.feedback()
        if cmd in FORBIDDEN:
            raise AssertionError("driver sent forbidden command 0x%02X" % cmd)
        val = struct.unpack("<i", bytes(data[1:5]))[0] if len(data) == 5 else None
        if len(data) == 1:
            if cmd == DISABLE:
                self.target, self.mode = None, 0
                return None
            if cmd == CLEAR_ERRORS:
                self.errors = 0
                return None
            if cmd == FEEDBACK:
                return self.feedback()
            reads = {GET_MODE: self.mode, GET_CURRENT: int(self.current), GET_POSITION: self.counts(),
                     GET_TARGET_POSITION: self.target or 0, GET_ERRORS: self.errors, GET_VOLTAGE: self.voltage,
                     GET_MOTOR_TEMP: self.motor_temp, GET_DRIVER_TEMP: self.driver_temp,
                     GET_MAX_CURRENT: self.max_current, GET_MIN_CURRENT: self.min_current,
                     GET_ABS_MAX_CURRENT: self.abs_max_current, GET_MAX_SPEED: self.max_speed,
                     GET_MIN_SPEED: self.min_speed, GET_MAX_POS: self.max_pos, GET_MIN_POS: self.min_pos,
                     GET_MODEL: 0x3040, GET_SW_VERSION: 0x01100702, GET_HW_VERSION: 1,
                     GET_SPEED: int(self.vel / (2 * math.pi) * self.ratio / SPEED_UNIT_HZ), **self.gains}
            if cmd in reads:
                return bytes([cmd]) + struct.pack("<i", int(reads[cmd]))
            return None
        if len(data) == 6 and cmd == FEEDBACK and data[1] == 0x40:      # read reduction ratio (7.3)
            return bytes([0x41, 0x40]) + struct.pack("<i", self.ratio)
        if val is None:
            return None
        sets = {SET_MAX_CURRENT: "max_current", SET_MIN_CURRENT: "min_current", SET_MAX_SPEED: "max_speed",
                SET_MIN_SPEED: "min_speed", SET_MAX_POS: "max_pos", SET_MIN_POS: "min_pos",
                SET_POSITION_LIMIT_ALL_MODES: "limit_all_modes"}
        if cmd in sets:
            setattr(self, sets[cmd], val)
            return None
        gain_set = {SET_SPEED_P: GET_SPEED_P, SET_SPEED_I: GET_SPEED_I, SET_POS_P: GET_POS_P, SET_POS_D: GET_POS_D}
        if cmd in gain_set:
            self.gains[gain_set[cmd]] = val
            return None
        if cmd == SET_POSITION_FB:
            if self.min_pos <= val <= self.max_pos and not self.errors:   # outside the limits: ignored (7.2)
                self.target, self.mode = val, 8
            return self.feedback()
        if cmd == SAVE_FLASH:
            return None
        return None

    def physics(self, dt):
        """A stiff position loop with current and speed limits, gravity, and the brake when disabled."""
        if self.comm_loss_ms and time.monotonic() - self.last_rx > self.comm_loss_ms / 1000.0:
            self.target, self.mode = None, 0
        if self.target is None or self.blocked:
            self.vel = 0.0                        # brake holds (or the joint just sits there / hits a stop)
            if self.target is None:
                self.current = 0.0
            return
        tgt = self.target / COUNTS_PER_TURN * 2 * math.pi
        kp, kd, kt = 60.0, 2.0, 0.6e-3 * self.ratio      # N*m/rad, N*m*s/rad, N*m per mA at the output
        tau = kp * (tgt - self.pos) - kd * self.vel
        self.current = max(self.min_current, min(self.max_current, tau / kt))
        acc = (self.current * kt - self.gravity * math.sin(self.pos + math.pi / 2)) / 0.01
        self.vel += acc * dt
        vmax = self.max_speed * SPEED_UNIT_HZ * 2 * math.pi / self.ratio
        self.vel = max(-vmax, min(vmax, self.vel))
        self.pos += self.vel * dt
        if abs(self.current) > 0.95 * self.abs_max_current:
            self.errors |= 1 << 6


class FakeBus:
    """Simulated modules on a simulated bus, advanced in real time by every send."""

    def __init__(self, modules):
        self.modules = {m.id: m for m in modules}
        self.pending = {}
        self.t = time.monotonic()

    def _advance(self):
        now = time.monotonic()
        dt = min(now - self.t, 0.05)
        self.t = now
        steps = max(1, int(dt / 0.001))
        for m in self.modules.values():
            for _ in range(steps):
                m.physics(dt / steps)

    def send(self, can_id, data):
        self._advance()
        m = self.modules.get(can_id)
        if m is not None:
            r = m.handle(bytes(data))
            if r is not None:
                self.pending[can_id] = r

    def recv(self, can_id, timeout):
        return self.pending.pop(can_id, None)

    def close(self):
        pass


# ---------------------------------------------------------------- joints and the controller

class Joint:
    def __init__(self, name, cfg):
        self.name = name
        self.id = int(cfg["can_id"])
        self.model = cfg.get("model", "")
        self.ratio = int(cfg.get("ratio", 101))
        self.sign = float(cfg.get("sign", 1.0))
        self.zero = float(cfg.get("zero_rad", 0.0))       # output angle (rad, module frame) that is joint angle 0
        self.lo, self.hi = (float(x) for x in cfg.get("soft_limits_rad", [-0.15, 0.15]))
        self.max_speed = float(cfg.get("max_speed_rad_s", 0.5))
        self.current_fraction = float(cfg.get("current_fraction", 0.35))
        self.max_tracking = float(cfg.get("max_tracking_error_rad", 0.2))
        self.max_temp = float(cfg.get("max_temp_c", 70))
        self.limits_measured = bool(cfg.get("limits_measured", False))

    def to_counts(self, q):
        return int(round((self.zero + self.sign * q) / (2 * math.pi) * COUNTS_PER_TURN))

    def from_counts(self, c):
        return (c / COUNTS_PER_TURN * 2 * math.pi - self.zero) * self.sign

    def speed_rad_s(self, raw):
        return self.sign * raw * SPEED_UNIT_HZ * 2 * math.pi / self.ratio

    def clamp(self, q):
        return min(self.hi, max(self.lo, q))


class Wrists:
    """Ti5 wrist modules with the safety rules in the module docstring. Use as a context manager: leaving it
    (normally, on Ctrl+C or on an error) disables every module."""

    def __init__(self, bus, config, timeout=0.02, log=print):
        self.bus, self.timeout, self.log = bus, timeout, log
        self.joints = [Joint(n, c) for n, c in config["joints"].items()]
        self.by_name = {j.name: j for j in self.joints}
        s = config.get("safety", {})
        self.voltage_range = tuple(s.get("bus_voltage_v", [20, 52]))
        self.comm_loss_ms = int(s.get("comm_loss_ms", 0))      # 0 = leave the module's setting alone
        self.csp_upload = int(s.get("csp_upload", 2))
        self.check_every = int(s.get("check_every_cycles", 25))
        self.q = {j.name: None for j in self.joints}
        self.cmd = {j.name: None for j in self.joints}
        self.enabled = False
        self.cycle = 0
        self.recover = False

    # -------------------------------------------- low level
    def ask(self, j, cmd):
        self.bus.send(j.id, frame(cmd))
        r = self.bus.recv(j.id, self.timeout)
        if r is None:
            raise EStop("%s (CAN id %d) did not answer 0x%02X" % (j.name, j.id, cmd))
        return parse_int(r, cmd)

    def tell(self, j, cmd, value=None):
        self.bus.send(j.id, frame(cmd, value))

    def feedback(self, j, target_counts=None):
        """0x44 (move + feedback) or 0x41 (feedback only) -> (current mA, speed rad/s, angle rad)."""
        if target_counts is None:
            self.bus.send(j.id, frame(FEEDBACK))
        else:
            self.bus.send(j.id, frame(SET_POSITION_FB, target_counts))
        r = self.bus.recv(j.id, self.timeout)
        if r is None:
            raise EStop("%s (CAN id %d) stopped answering" % (j.name, j.id))
        cur, spd, pos = parse_feedback(r)
        return cur, j.speed_rad_s(spd), j.from_counts(pos)

    def disable_all(self):
        for j in self.joints:
            try:
                self.bus.send(j.id, frame(DISABLE))
            except Exception as e:   # keep going: every module must get it
                self.log("disable %s failed: %s" % (j.name, e))
        self.enabled = False

    # -------------------------------------------- checks
    def health(self, j):
        """Errors, temperatures, bus voltage -> EStop on anything wrong."""
        err = self.ask(j, GET_ERRORS)
        if err:
            raise EStop("%s reports errors 0x%08X: %s" % (j.name, err, errors_text(err)))
        for cmd, what in ((GET_MOTOR_TEMP, "motor"), (GET_DRIVER_TEMP, "driver")):
            t = self.ask(j, cmd)
            if t > j.max_temp:
                raise EStop("%s %s temperature %d C over %d C" % (j.name, what, t, j.max_temp))
        v = self.ask(j, GET_VOLTAGE)
        if not self.voltage_range[0] <= v <= self.voltage_range[1]:
            raise EStop("%s bus voltage %d V outside %s V" % (j.name, v, self.voltage_range))

    def status(self, j):
        out = {"can_id": j.id}
        for name, cmd in (("model", GET_MODEL), ("software", GET_SW_VERSION), ("mode", GET_MODE),
                          ("errors", GET_ERRORS), ("voltage_v", GET_VOLTAGE), ("motor_temp_c", GET_MOTOR_TEMP),
                          ("driver_temp_c", GET_DRIVER_TEMP), ("max_current_ma", GET_MAX_CURRENT),
                          ("abs_max_current_ma", GET_ABS_MAX_CURRENT), ("max_speed_0.01hz", GET_MAX_SPEED),
                          ("max_pos_counts", GET_MAX_POS), ("min_pos_counts", GET_MIN_POS)):
            out[name] = self.ask(j, cmd)
        self.bus.send(j.id, bytes([FEEDBACK, 0x40, 0, 0, 0, 0]))   # reduction ratio (6-byte 0x41, manual 7.3)
        r = self.bus.recv(j.id, self.timeout)
        out["ratio"] = struct.unpack("<i", r[2:6])[0] if r and len(r) == 6 and r[1] == 0x40 else None
        out["mode"] = MODES.get(out["mode"], out["mode"])
        out["errors"] = errors_text(out["errors"])
        out["angle_rad"] = round(j.from_counts(self.ask(j, GET_POSITION)), 4)
        return out

    def gains(self, j):
        return {n: self.ask(j, c) for n, c in (("speed_P", GET_SPEED_P), ("speed_I", GET_SPEED_I),
                                                ("speed_D", GET_SPEED_D), ("pos_P", GET_POS_P), ("pos_I", GET_POS_I),
                                                ("pos_D", GET_POS_D))}

    # -------------------------------------------- start, step, stop
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.disable_all()
        return False

    def start(self):
        """Read every joint, set the module limits, then hold each joint where it is."""
        for j in self.joints:
            self.tell(j, CLEAR_ERRORS)
            self.health(j)
            ratio = self.status(j)["ratio"]
            if ratio is not None and ratio != j.ratio:
                raise EStop("%s: module says ratio %d, wrist_config.json says %d" % (j.name, ratio, j.ratio))
            q = j.from_counts(self.ask(j, GET_POSITION))
            inside = j.lo - 1e-3 <= q <= j.hi + 1e-3
            if not inside and not self.recover:
                raise EStop("%s is at %.3f rad, outside its soft limits [%.3f, %.3f]: not driving it (use --recover "
                            "to let it move back in)" % (j.name, q, j.lo, j.hi))
            # the module's own limits: soft limits, or (recovering) wide enough to include where it is now
            lo, hi = (min(j.lo, q - 0.02), max(j.hi, q + 0.02)) if not inside else (j.lo, j.hi)
            c_lo, c_hi = sorted((j.to_counts(lo), j.to_counts(hi)))
            self.tell(j, SET_MAX_POS, c_hi)
            self.tell(j, SET_MIN_POS, c_lo)
            self.tell(j, SET_POSITION_LIMIT_ALL_MODES, 1)
            abs_max = self.ask(j, GET_ABS_MAX_CURRENT)
            self.tell(j, SET_MAX_CURRENT, int(abs_max * j.current_fraction))
            self.tell(j, SET_MIN_CURRENT, -int(abs_max * j.current_fraction))
            vmax = int(j.max_speed / (2 * math.pi) * j.ratio / SPEED_UNIT_HZ)
            self.tell(j, SET_MAX_SPEED, vmax)
            self.tell(j, SET_MIN_SPEED, -vmax)
            if self.comm_loss_ms:   # the module stops by itself if this program (or the cable) dies
                self.bus.send(j.id, bytes([SET_COMM_LOSS]) + struct.pack("<HH", self.csp_upload, self.comm_loss_ms))
                if self.bus.recv(j.id, self.timeout) is None:
                    raise EStop("%s did not answer the comm-loss setting (0x59)" % j.name)
            self.q[j.name] = self.cmd[j.name] = q
            self.log("%s: at %.3f rad, limits [%.3f, %.3f] rad%s, current limit %d mA, speed limit %.2f rad/s"
                     % (j.name, q, j.lo, j.hi, "" if j.limits_measured else " (NOT MEASURED YET)",
                        int(abs_max * j.current_fraction), j.max_speed))
        for j in self.joints:   # hold: command exactly where each joint is
            self._drive(j, self.q[j.name])
        self.enabled = True

    def _drive(self, j, q_cmd):
        cur, spd, q = self.feedback(j, j.to_counts(q_cmd))
        self.q[j.name] = q
        if abs(q - q_cmd) > j.max_tracking:
            raise EStop("%s is %.3f rad from its target (limit %.3f): blocked, too weak or wrong direction"
                        % (j.name, abs(q - q_cmd), j.max_tracking))
        return cur, spd, q

    def step(self, targets, dt):
        """One control cycle: move each named joint towards targets[name] (rad) within its limits and speed."""
        if not self.enabled:
            raise EStop("not started")
        self.cycle += 1
        out = {}
        for j in self.joints:
            c = self.cmd[j.name]
            want = targets.get(j.name, c)
            # inside the soft limits, or (only when recovering from outside) no further out than it already is
            want = min(max(want, min(j.lo, c)), max(j.hi, c))
            d = max(-j.max_speed * dt, min(j.max_speed * dt, want - c))
            self.cmd[j.name] += d
            out[j.name] = self._drive(j, self.cmd[j.name])
            if self.cycle % self.check_every == 0:
                self.health(j)
        return out

    def move_to(self, targets, rate=100.0, settle=0.5):
        """Ramp to targets and wait until there (or settle seconds past the ramp)."""
        dt = 1.0 / rate
        t_end = None
        while True:
            t0 = time.monotonic()
            self.step(targets, dt)
            done = all(abs(self.cmd[n] - self.by_name[n].clamp(v)) < 1e-6 for n, v in targets.items())
            if done and t_end is None:
                t_end = time.monotonic() + settle
            if t_end is not None and time.monotonic() >= t_end:
                return
            time.sleep(max(0.0, dt - (time.monotonic() - t0)))


# ---------------------------------------------------------------- config

def load_config(path=CONFIG):
    return json.loads(Path(path).read_text())


def save_config(cfg, path=CONFIG):
    Path(path).write_text(json.dumps(cfg, indent=2) + "\n")


def fake_bus(cfg, **kw):
    return FakeBus([FakeModule(int(c["can_id"]), ratio=int(c.get("ratio", 101)), **kw)
                    for c in cfg["joints"].values()])


def open_bus(args, cfg):
    if args.bus == "fake":
        return fake_bus(cfg)
    return CanBus(args.bus, args.channel, args.bitrate)


# ---------------------------------------------------------------- self-test (fake modules)

def selftest(cfg):
    """Every safety path against simulated modules. Returns the number of failures."""
    fails, done = [], []

    def check(name, ok, detail=""):
        done.append(name)
        print("%-74s %s%s" % (name, "ok" if ok else "FAIL", "" if ok else "  " + detail))
        if not ok:
            fails.append(name)

    quiet = lambda *a: None  # noqa: E731
    names = list(cfg["joints"])
    j0 = names[0]

    # frames
    check("frame layout: 0x44 + int32 little-endian", frame(SET_POSITION_FB, 1000000) == bytes.fromhex("4440420f00"))
    check("feedback parse: manual's example 01 00 02 00 03 00 00 00",
          parse_feedback(bytes.fromhex("0100020003000000")) == (1, 2, 3))
    try:
        frame(0x3A, 0)
        check("forbidden commands refused (0x3A electrical angle)", False)
    except ValueError:
        check("forbidden commands refused (0x3A electrical angle)", True)

    # start holds where it is, never a jump
    bus = fake_bus(cfg)
    m = bus.modules[int(cfg["joints"][j0]["can_id"])]
    m.pos = 0.05
    with Wrists(bus, cfg, log=quiet) as w:
        w.start()
        first = [d for d in m.log if d[0] == SET_POSITION_FB][0]
        check("start: first target is where the joint already is",
              abs(w.by_name[j0].from_counts(struct.unpack("<i", first[1:5])[0]) - 0.05) < 1e-4)
        check("start: module position limits set and enabled in all modes",
              m.max_pos < 2 ** 31 - 1 and m.min_pos > -2 ** 31 and m.limit_all_modes == 1)
        check("start: module current limit = fraction of absolute max",
              m.max_current == int(m.abs_max_current * w.by_name[j0].current_fraction))
        # speed limit
        t0 = time.monotonic()
        w.move_to({j0: 0.1}, settle=0.2)
        took = time.monotonic() - t0
        check("ramp: 0.05 rad at %.2f rad/s takes >= %.2f s" % (w.by_name[j0].max_speed, 0.05 / w.by_name[j0].max_speed),
              took >= 0.05 / w.by_name[j0].max_speed * 0.9, "took %.3f s" % took)
        check("ramp: arrived", abs(w.q[j0] - 0.1) < 0.01, "at %.3f" % w.q[j0])
        # clamp to soft limits
        w.move_to({j0: 5.0}, settle=0.3)
        check("soft limit: target 5 rad clamped to %.2f" % w.by_name[j0].hi,
              abs(w.cmd[j0] - w.by_name[j0].hi) < 1e-6 and w.q[j0] <= w.by_name[j0].hi + 0.01, "at %.3f" % w.q[j0])
    check("exit: every module disabled", all(mm.target is None for mm in bus.modules.values()))

    # outside the limits at start
    bus = fake_bus(cfg)
    m = bus.modules[int(cfg["joints"][j0]["can_id"])]
    m.pos = 0.5
    try:
        with Wrists(bus, cfg, log=quiet) as w:
            w.start()
        check("start outside soft limits: refused", False)
    except EStop:
        check("start outside soft limits: refused", m.target is None and m.mode == 0)
    with Wrists(bus, cfg, log=quiet) as w:
        w.recover = True
        w.start()
        w.move_to({j0: 0.0}, settle=0.3)
        check("--recover: moves back inside, never further out", w.q[j0] <= w.by_name[j0].hi + 0.01, "at %.3f" % w.q[j0])

    # e-stops
    def estop_case(name, arm, steps=400, c=cfg):
        bus = fake_bus(c)
        mm = bus.modules[int(c["joints"][j0]["can_id"])]
        try:
            with Wrists(bus, c, log=quiet) as w:
                w.start()
                arm(mm)
                for _ in range(steps):
                    w.step({j0: 0.1}, 0.01)
                    time.sleep(0.002)
            check(name, False, "no e-stop")
        except EStop as e:
            # a module that stopped answering can't hear the disable either: every OTHER one must be off
            check(name, all(x.target is None for x in bus.modules.values() if not x.silent), str(e))
        return mm

    mm = estop_case("e-stop: module stops answering (cable)", lambda mm: setattr(mm, "silent", True))
    check("  (cut cable: that module keeps its last target unless comm-loss is set)", mm.target is not None)
    c2 = json.loads(json.dumps(cfg))
    c2["safety"]["comm_loss_ms"] = 100
    mm = estop_case("e-stop: cut cable with comm-loss 100 ms", lambda mm: setattr(mm, "silent", True), c=c2)
    time.sleep(0.15)
    mm.physics(0.001)
    check("  comm-loss: the cut-off module stops itself", mm.target is None)
    estop_case("e-stop: error bit (encoder)", lambda mm: setattr(mm, "errors", 1 << 16))
    estop_case("e-stop: motor over temperature", lambda mm: setattr(mm, "motor_temp", 95))
    estop_case("e-stop: bus voltage low", lambda mm: setattr(mm, "voltage", 15))
    tight = json.loads(json.dumps(cfg))
    tight["joints"][j0]["max_tracking_error_rad"] = 0.05
    estop_case("e-stop: blocked joint (tracking error)", lambda mm: setattr(mm, "blocked", True), c=tight)

    # Ctrl+C
    bus = fake_bus(cfg)
    try:
        with Wrists(bus, cfg, log=quiet) as w:
            w.start()
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        check("Ctrl+C: every module disabled", all(x.target is None for x in bus.modules.values()))

    # nothing forbidden was ever sent (FakeModule.handle asserts on it, so reaching here means none)
    check("no forbidden command reached any module", True)
    print("%d of %d checks failed: %s" % (len(fails), len(done), ", ".join(fails)) if fails
          else "all %d checks passed" % len(done))
    return len(fails)


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bus", default="fake", help="fake, or a python-can interface (canalystii, pcan, slcan, "
                                                  "gs_usb, socketcan, ...)")
    ap.add_argument("--channel", default="0", help="adapter channel (python-can), e.g. 0, PCAN_USBBUS1, COM5, can0")
    ap.add_argument("--bitrate", type=int, default=BITRATE)
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--recover", action="store_true", help="allow joints outside their soft limits, only moving inwards")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="every safety path against fake modules")
    sc = sub.add_parser("scan", help="which CAN ids answer")
    sc.add_argument("--ids", default="1-16")
    sub.add_parser("status", help="every configured joint: angle, mode, errors, temperatures, limits")
    g = sub.add_parser("gains", help="read a joint's PID gains")
    g.add_argument("joint")
    sg = sub.add_parser("set-gains", help="set a joint's position/speed gains (RAM only, gone at power off)")
    sg.add_argument("joint")
    sg.add_argument("--pos-p", type=int)
    sg.add_argument("--pos-d", type=int)
    sg.add_argument("--speed-p", type=int)
    sg.add_argument("--speed-i", type=int)
    sv = sub.add_parser("save-gains", help="save the module's current parameters to its flash (stopped only)")
    sv.add_argument("joint")
    sv.add_argument("--write", action="store_true", help="really write flash")
    jg = sub.add_parser("jog", help="move one joint by DELTA rad (ramped, clamped), then hold")
    jg.add_argument("joint")
    jg.add_argument("delta", type=float)
    jg.add_argument("--hold", type=float, default=2.0)
    h = sub.add_parser("hold", help="hold every joint where it is")
    h.add_argument("--seconds", type=float, default=10.0)
    rl = sub.add_parser("record-limit", help="store a joint's current angle as its min or max (in wrist_config.json)")
    rl.add_argument("joint")
    rl.add_argument("side", choices=["min", "max"])
    rl.add_argument("--margin", type=float, default=0.05, help="rad kept away from the measured stop")
    zr = sub.add_parser("set-zero", help="store a joint's current angle as its zero (in wrist_config.json)")
    zr.add_argument("joint")
    sub.add_parser("estop", help="disable every configured module (brakes close)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.cmd == "selftest":
        return 1 if selftest(cfg) else 0
    bus = open_bus(args, cfg)
    try:
        if args.cmd == "scan":
            a, b = (int(x) for x in args.ids.split("-"))
            for cid in range(a, b + 1):
                bus.send(cid, frame(GET_MODEL))
                r = bus.recv(cid, 0.05)
                if r is not None:
                    print("CAN id %d answers: model 0x%X" % (cid, parse_int(r, GET_MODEL)))
            return 0
        w = Wrists(bus, cfg)
        w.recover = args.recover
        with w:
            if args.cmd == "estop":
                return 0
            if args.cmd == "status":
                for j in w.joints:
                    print(j.name, json.dumps(w.status(j)))
                return 0
            if args.cmd == "gains":
                print(json.dumps(w.gains(w.by_name[args.joint])))
                return 0
            if args.cmd == "set-gains":
                j = w.by_name[args.joint]
                before = w.gains(j)
                for v, cmd in ((args.pos_p, SET_POS_P), (args.pos_d, SET_POS_D), (args.speed_p, SET_SPEED_P),
                               (args.speed_i, SET_SPEED_I)):
                    if v is not None:
                        w.tell(j, cmd, v)
                print("before", json.dumps(before), "\nafter ", json.dumps(w.gains(j)))
                return 0
            if args.cmd == "save-gains":
                j = w.by_name[args.joint]
                if w.ask(j, GET_MODE) != 0:
                    raise SystemExit("module is not stopped; run estop first")
                if not args.write:
                    print("would save %s's parameters to flash; add --write" % j.name)
                    return 0
                w.bus.send(j.id, bytes([SAVE_FLASH]))
                print("saved")
                return 0
            if args.cmd in ("record-limit", "set-zero"):
                j = w.by_name[args.joint]
                c = w.ask(j, GET_POSITION)
                jc = cfg["joints"][j.name]
                if args.cmd == "set-zero":
                    jc["zero_rad"] = round(c / COUNTS_PER_TURN * 2 * math.pi, 5)
                    print("%s zero = %.5f rad (module angle)" % (j.name, jc["zero_rad"]))
                else:
                    q = j.from_counts(c)
                    lim = list(jc.get("soft_limits_rad", [j.lo, j.hi]))
                    lim[0 if args.side == "min" else 1] = round(q + (args.margin if args.side == "min" else -args.margin), 4)
                    jc["soft_limits_rad"] = lim
                    jc.setdefault("stops_measured_rad", {})[args.side] = round(q, 4)
                    jc["limits_measured"] = "min" in jc["stops_measured_rad"] and "max" in jc["stops_measured_rad"]
                    print("%s %s stop at %.4f rad -> soft limits %s" % (j.name, args.side, q, lim))
                save_config(cfg, args.config)
                return 0
            w.start()
            if args.cmd == "jog":
                j = w.by_name[args.joint]
                w.move_to({j.name: w.q[j.name] + args.delta})
                end = time.monotonic() + args.hold
                while time.monotonic() < end:
                    w.step({}, 0.01)
                    time.sleep(0.01)
                print("%s at %.4f rad (commanded %.4f)" % (j.name, w.q[j.name], w.cmd[j.name]))
            elif args.cmd == "hold":
                end = time.monotonic() + args.seconds
                while time.monotonic() < end:
                    w.step({}, 0.01)
                    time.sleep(0.01)
                print(" ".join("%s %.4f" % kv for kv in w.q.items()))
        return 0
    except EStop as e:
        print("E-STOP: %s (every module disabled)" % e)
        return 2
    finally:
        bus.close()


if __name__ == "__main__":
    sys.exit(main())

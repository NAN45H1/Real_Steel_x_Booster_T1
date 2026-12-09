"""Hand drivers against fake hands, and the live hands loop with a real UDP stream and relay."""
import json
import socket
import threading
import time
import unittest
from unittest import mock

import lindy_hand_drivers as drivers
import lindy_hands as lh
import lindy_hands_live as live

POSE = [0, 200, 400, 600, 800, 1000]


class DriverTests(unittest.TestCase):
    def check(self, spec):
        hand, cleanup = drivers.open_hand(spec)
        try:
            hand.clear_errors()
            hand.set_speeds([1000] * 6)
            hand.set_forces([500] * 6)
            hand.set_angles(POSE)
            drivers.wait_until(hand, POSE)  # raises unless every finger gets there
            hand.set_angles([-1, -1, -1, -1, -1, 0])  # -1 leaves a finger where it is
            drivers.wait_until(hand, POSE[:5] + [0])  # raises unless every finger gets there
        finally:
            cleanup()

    def test_fake_serial(self):
        self.check("fake-serial")

    def test_fake_modbus(self):
        self.check("fake-modbus")

    def test_modbus_wire_format(self):
        server = drivers.FakeModbusHand()
        hand = drivers.ModbusHand("127.0.0.1", server.port)
        try:
            hand.write_shorts(drivers.rh56.SPEED_SET, [1, 2, 3, 4, 5, -1])
            self.assertEqual(hand.read_shorts(drivers.rh56.SPEED_SET), [1, 2, 3, 4, 5, -1])
            # the fake keeps the hand's little-endian byte memory
            self.assertEqual(server.sim._get(drivers.rh56.SPEED_SET), [1, 2, 3, 4, 5, -1])
        finally:
            hand.close()
            server.close()

    def test_dead_modbus_hand_raises(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        with self.assertRaises(drivers.HandError):
            drivers.ModbusHand("127.0.0.1", port).set_angles(POSE)

    def test_bad_spec(self):
        with self.assertRaises(ValueError):
            drivers.open_hand("usb:3")


class LiveTests(unittest.TestCase):
    def test_gloves_drive_both_hands_and_stream_is_relayed(self):
        relay = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        relay.bind(("127.0.0.1", 0))
        relay.settimeout(2)
        receiver = lh.rokoko.StudioReceiver(0, relay=("127.0.0.1", relay.getsockname()[1]))
        outputs = {"left": live.HandOutput("left", "fake-serial", 1000, 500, 100),
                   "right": live.HandOutput("right", "fake-modbus", 1000, 500, 100)}
        mapper = lh.BothHands(None, smoothing=0.0)
        packet = json.dumps(lh.glove_frame({"left": [1] * 6, "right": [0] * 4 + [1, 0]})).encode()

        def send():
            out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            for _ in range(40):
                out.sendto(packet, ("127.0.0.1", receiver.port))
                time.sleep(0.01)
            out.close()

        threading.Thread(target=send, daemon=True).start()
        try:
            with mock.patch.object(lh, "_stdin_key", return_value=None):
                live.run(mapper, outputs, receiver, False, 0.6)
            self.assertEqual(relay.recvfrom(1 << 17)[0], packet)
            drivers.wait_until(outputs["left"].hand, [0] * 6)  # raises unless every finger gets there
            want = [1000] * 4 + [0, 1000]
            drivers.wait_until(outputs["right"].hand, want)  # raises unless every finger gets there
        finally:
            for o in outputs.values():
                o.open_and_close()
            relay.close()


if __name__ == "__main__":
    unittest.main()

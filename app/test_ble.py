"""Tests for lindy_ble.py against a fake Lindy that speaks Booster's Bluetooth protocol."""
import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lindy_ble as ble
from lindy_ble import decode, encode


class FakeLindy:
    """Answers BluetoothRequests like Booster's robot (as read from their app). password=None: no robot password."""

    def __init__(self, password=None):
        self.password = password
        self.sent = []
        self.wifi_joined = None
        self.hotspot = False

    async def send(self, data, rid, timeout):
        self.sent.append(data)
        f = decode(data)
        api, token, payload = f[1][0], f.get(4, [b""])[0].decode(), decode(f.get(3, [b""])[0])
        assert f[2][0].decode() == rid and f[5] == [1]
        status, reply = ble.OK, b""
        if self.password and api != ble.AUTH_USER and token != "tok":
            status = 7
        elif api == ble.SERIAL:
            reply = encode([(1, "T1-0042")])
        elif api == ble.AUTH_SETTINGS:
            reply = encode([(1, bool(self.password))])
        elif api == ble.AUTH_USER:
            ok = payload[1][0].decode() == self.password
            reply = encode([(1, 0 if ok else 3), (2, "tok" if ok else "")])
        elif api == ble.LIST_WIFI:
            reply = encode([(1, encode([(1, "id1"), (2, "nhy"), (3, -40 & (2**64 - 1)), (4, True)])),
                            (1, encode([(2, "cafe"), (3, -80 & (2**64 - 1)), (5, True)]))])
        elif api == ble.JOIN_WIFI:
            ssid, pw = payload[1][0].decode(), payload[2][0].decode()
            ok = (ssid, pw) == ("nhy", "secret")
            self.wifi_joined = ssid if ok else None
            reply = encode([(1, ok), (2, "" if ok else "bad password"), (3, "192.168.10.55" if ok else "")])
        elif api == ble.SWITCH_HOTSPOT:
            self.hotspot = bool(payload.get(1, [0])[0])
            reply = encode([(1, self.hotspot), (2, "hotpass" if self.hotspot else "")])
        return encode([(1, api), (2, rid), (3, reply), (4, status), (5, 1)])


def run(coro):
    return asyncio.run(coro)


class ProtobufTest(unittest.TestCase):
    def test_serial_request_matches_booster_bytes(self):
        data, rid = ble.request(ble.SERIAL)
        self.assertEqual(len(data), 44)
        self.assertEqual(data[:6], bytes.fromhex("08a78d061224"))
        self.assertEqual(data[6:42].decode(), rid)
        self.assertEqual(data[42:], bytes.fromhex("2801"))

    def test_hotspot_off_has_no_payload(self):
        data, _ = ble.request(ble.SWITCH_HOTSPOT, encode([(1, False)]))
        self.assertNotIn(3, decode(data))

    def test_old_robot_without_version_is_success(self):
        reply = ble.response(encode([(1, ble.SERIAL), (2, "x"), (4, 5)]))
        self.assertEqual(reply["status"], ble.OK)


class LindyTest(unittest.TestCase):
    def test_info(self):
        info = run(ble.Lindy(FakeLindy()).info())
        self.assertEqual(info, {"serial": "T1-0042", "api_version": 1, "password": False})

    def test_wifi_list(self):
        nets = run(ble.Lindy(FakeLindy()).wifi())
        self.assertEqual(nets, [{"name": "nhy", "signal": -40, "connected": True, "open": False},
                                {"name": "cafe", "signal": -80, "connected": False, "open": True}])

    def test_join_returns_ip(self):
        fake = FakeLindy()
        self.assertEqual(run(ble.Lindy(fake).join("nhy", "secret")), "192.168.10.55")
        self.assertEqual(fake.wifi_joined, "nhy")

    def test_join_wrong_password(self):
        with self.assertRaisesRegex(ble.BleError, "bad password"):
            run(ble.Lindy(FakeLindy()).join("nhy", "nope"))

    def test_hotspot(self):
        fake = FakeLindy()
        self.assertEqual(run(ble.Lindy(fake).hotspot(True)), "hotpass")
        self.assertTrue(fake.hotspot)
        run(ble.Lindy(fake).hotspot(False))
        self.assertFalse(fake.hotspot)

    def test_password_needs_login(self):
        fake = FakeLindy(password="robopw")
        with self.assertRaisesRegex(ble.BleError, "--login"):
            run(ble.Lindy(fake).info())

        async def logged_in():
            lindy = ble.Lindy(fake, ask_password=lambda _: "robopw")
            await lindy.login()
            return await lindy.info()
        self.assertEqual(run(logged_in())["serial"], "T1-0042")

    def test_wrong_robot_password(self):
        lindy = ble.Lindy(FakeLindy(password="robopw"), ask_password=lambda _: "nope")
        with self.assertRaisesRegex(ble.BleError, "wrong robot password"):
            run(lindy.login())


class FakeClient:
    """bleak's BleakClient, as far as BleakLink uses it: the fake Lindy answers each write by notification."""

    def __init__(self, mtu=247):
        self.mtu_size = mtu
        self.robot = FakeLindy()

    async def start_notify(self, char, callback):
        assert char == ble.CHARACTERISTIC
        self.callback = callback

    async def write_gatt_char(self, char, data, response):
        assert char == ble.CHARACTERISTIC and response is False
        rid = decode(data)[2][0].decode()
        reply = await self.robot.send(data, rid, 1)
        asyncio.get_running_loop().call_soon(self.callback, None, bytearray(b"junk") + b"")  # unparsable: ignored
        asyncio.get_running_loop().call_soon(self.callback, None, bytearray(reply))


class BleakLinkTest(unittest.TestCase):
    def test_request_reply_by_notification(self):
        async def go():
            link = ble.BleakLink(FakeClient())
            await link.start()
            return await ble.Lindy(link).info()
        self.assertEqual(run(go())["serial"], "T1-0042")

    def test_small_mtu_fails_fast(self):
        async def go():
            link = ble.BleakLink(FakeClient(mtu=23))
            await link.start()
            await ble.Lindy(link).info()
        with self.assertRaisesRegex(ble.BleError, "MTU"):
            run(go())


if __name__ == "__main__":
    unittest.main()

"""Set up Lindy over Bluetooth, the way Booster's app does: find it, read it, put it on Wi-Fi or turn on its hotspot.

Run it on a laptop (Windows, Mac or Linux) with Bluetooth, next to Lindy:

    pip install bleak==1.1.1
    python app/lindy_ble.py info                 # serial number, Bluetooth API version, password on/off
    python app/lindy_ble.py wifi                 # Wi-Fi networks Lindy can see
    python app/lindy_ble.py join "MyWiFi"        # asks for the Wi-Fi password, prints Lindy's new IP
    python app/lindy_ble.py hotspot on           # Lindy's own Wi-Fi; prints its password (Lindy is 192.168.50.1)

If Lindy has a robot password set (in Booster's app), it is asked for when Lindy wants it, as in Booster's app.

The protocol is Booster's own (read from their app, v1.8.3): one BLE characteristic; each request is a protobuf
BluetoothRequest written without response, each reply one BluetoothResponse notification. No encryption: like
Booster's app, the Wi-Fi password crosses Bluetooth as plain text.
"""
import argparse
import asyncio
import getpass
import uuid

SERVICES = {"1903210e-0000-1000-8000-00805f9b34fa",  # T1
            "1903210e-0000-1000-8000-00805f9b34fb",  # older robots
            "1903210e-0000-1000-8000-00805f9b34fc",  # K1
            "1903210e-0000-1000-8000-00805f9b34fd"}  # T2
CHARACTERISTIC = "1903310e-0000-1000-8000-00805f9b34fb"
NAME = "Booster T1"

LIST_WIFI, JOIN_WIFI, AUTH_USER, AUTH_SETTINGS, API_VERSION, SWITCH_HOTSPOT, SERIAL = (
    100000, 100001, 100003, 100004, 100005, 100006, 100007)
OK = 1                          # booster.proto.OperationStatus.OPERATION_SUCCESS
NEEDS_LOGIN = {2001, 2002}      # AUTH_INVALID_TOKEN, AUTH_TOKEN_EXPIRED
AUTH_OK = 1                     # booster.proto.rpc.AuthOperationStatus.AUTHOP_SUCCESS
HOTSPOT_IP = "192.168.50.1"
TIMEOUT = 20.0       # s; Booster's app waits 20 s, 30 s for joining Wi-Fi
JOIN_TIMEOUT = 30.0


class BleError(Exception):
    pass


# --- protobuf, by hand: only varints and length-delimited fields are used ---------------------------------------

def _varint(n):
    out = bytearray()
    n &= (1 << 64) - 1
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def encode(fields):
    """fields: [(number, value)], value int/bool (varint) or str/bytes (length-delimited). Zero/empty are left out,
    as proto3 does."""
    out = bytearray()
    for number, value in fields:
        if isinstance(value, (bool, int)):
            if value:
                out += _varint(number << 3) + _varint(int(value))
        else:
            data = value.encode() if isinstance(value, str) else value
            if data:
                out += _varint(number << 3 | 2) + _varint(len(data)) + data
    return bytes(out)


def decode(data):
    """{number: [values]}: varints as int, length-delimited as bytes."""
    fields, i = {}, 0
    while i < len(data):
        key, i = _read_varint(data, i)
        number, kind = key >> 3, key & 7
        if kind == 0:
            value, i = _read_varint(data, i)
        elif kind == 2:
            size, i = _read_varint(data, i)
            value, i = bytes(data[i:i + size]), i + size
        else:
            raise BleError("unexpected protobuf wire type %d" % kind)
        fields.setdefault(number, []).append(value)
    return fields


def _read_varint(data, i):
    n = shift = 0
    while True:
        b = data[i]
        i += 1
        n |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            return n, i


def _one(fields, number, default):
    return fields.get(number, [default])[-1]


def _text(fields, number):
    return _one(fields, number, b"").decode()


# --- messages -------------------------------------------------------------------------------------------------

def request(api_id, payload=b"", token=""):
    """A BluetoothRequest: (bytes, its uuid)."""
    rid = str(uuid.uuid4())
    return encode([(1, api_id), (2, rid), (3, payload), (4, token), (5, 1)]), rid


def response(data):
    """A BluetoothResponse as a dict. A robot with server_version 0 sends no status: that is success, as in the app."""
    f = decode(data)
    version = _one(f, 5, 0)
    return {"api_id": _one(f, 1, 0), "uuid": _text(f, 2), "payload": _one(f, 3, b""),
            "status": _one(f, 4, OK) if version > 0 else OK, "version": version}


def wifi_list(payload):
    """BluetoothGetConnectableWifiListResponse -> [{name, signal, connected, open}]."""
    out = []
    for item in decode(payload).get(1, []):
        w = decode(item)
        out.append({"name": _text(w, 2), "signal": _signed(_one(w, 3, 0)), "connected": bool(_one(w, 4, 0)),
                    "open": bool(_one(w, 5, 0))})
    return out


def _signed(n):  # int32 varints of negative numbers come as 64-bit two's complement
    return n - (1 << 64) if n >= 1 << 63 else n


# --- talking to Lindy -------------------------------------------------------------------------------------------

class Lindy:
    """One Bluetooth connection to Lindy. `link` sends bytes and returns the reply bytes (BleakLink, or a fake)."""

    def __init__(self, link, ask_password=getpass.getpass):
        self.link = link
        self.ask_password = ask_password
        self.token = ""

    async def call(self, api_id, payload=b"", timeout=TIMEOUT):
        data, rid = request(api_id, payload, self.token)
        reply = response(await self.link.send(data, rid, timeout))
        if reply["status"] in NEEDS_LOGIN and api_id != AUTH_USER and not self.token:
            await self.login()
            return await self.call(api_id, payload, timeout)
        if reply["status"] != OK:
            raise BleError("Lindy refused request %d with status %d" % (api_id, reply["status"]))
        return decode(reply["payload"]), reply

    async def login(self):
        f, _ = await self.call(AUTH_USER, encode([(1, self.ask_password("Lindy's robot password: "))]))
        if _one(f, 1, 0) != AUTH_OK or not _text(f, 2):
            raise BleError("wrong robot password (status %d)" % _one(f, 1, 0))
        self.token = _text(f, 2)

    async def info(self):
        serial, _ = await self.call(SERIAL)
        _, version = await self.call(API_VERSION)
        auth, _ = await self.call(AUTH_SETTINGS)
        return {"serial": _text(serial, 1), "api_version": version["version"],
                "password": bool(_one(auth, 1, 0))}

    async def wifi(self):
        _, reply = await self.call(LIST_WIFI)
        return wifi_list(reply["payload"])

    async def join(self, ssid, password):
        f, _ = await self.call(JOIN_WIFI, encode([(1, ssid), (2, password)]), JOIN_TIMEOUT)
        if not _one(f, 1, 0):
            raise BleError("Lindy could not join %r: %s" % (ssid, _text(f, 2) or "no reason given"))
        return _text(f, 3)

    async def hotspot(self, on):
        f, _ = await self.call(SWITCH_HOTSPOT, encode([(1, on)]))
        if _text(f, 3):
            raise BleError("hotspot: " + _text(f, 3))
        return _text(f, 2)


class BleakLink:
    """Booster's framing over bleak: write without response, reply by notification, matched by uuid."""

    def __init__(self, client):
        self.client = client
        self.waiting = {}

    async def start(self):
        await self.client.start_notify(CHARACTERISTIC, self._notified)

    def _notified(self, _char, data):
        try:
            reply = response(bytes(data))
        except (BleError, IndexError):
            return
        future = self.waiting.pop(reply["uuid"], None)
        if future and not future.done():
            future.set_result(bytes(data))

    async def send(self, data, rid, timeout):
        if len(data) > self.client.mtu_size - 3:
            raise BleError("request of %d bytes does not fit the Bluetooth MTU of %d" % (len(data), self.client.mtu_size))
        future = asyncio.get_running_loop().create_future()
        self.waiting[rid] = future
        await self.client.write_gatt_char(CHARACTERISTIC, data, response=False)
        try:
            return await asyncio.wait_for(future, timeout)
        except asyncio.TimeoutError:
            self.waiting.pop(rid, None)
            raise BleError("Lindy did not answer within %g s" % timeout)


async def find(timeout=10.0):
    from bleak import BleakScanner
    found = await BleakScanner.discover(timeout=timeout, return_adv=True)
    robots = [(d, adv) for d, adv in found.values()
              if SERVICES & {u.lower() for u in adv.service_uuids} or (d.name or "").startswith(NAME)]
    if not robots:
        raise BleError("no Booster robot found over Bluetooth. Is Lindy on and near this computer?")
    device, adv = max(robots, key=lambda r: r[1].rssi)
    print("Found %s (%s), signal %d dBm" % (device.name, device.address, adv.rssi))
    return device


async def main_async(args):
    from bleak import BleakClient
    device = await find()
    async with BleakClient(device) as client:
        link = BleakLink(client)
        await link.start()
        lindy = Lindy(link)
        if args.command == "info":
            for k, v in (await lindy.info()).items():
                print("%-12s %s" % (k, v))
        elif args.command == "wifi":
            for w in sorted(await lindy.wifi(), key=lambda w: -w["signal"]):
                print("%-32s %4d %s%s" % (w["name"], w["signal"], "open" if w["open"] else "locked",
                                          "  (connected)" if w["connected"] else ""))
        elif args.command == "join":
            ip = await lindy.join(args.ssid, getpass.getpass("Password for %s: " % args.ssid))
            print("Lindy joined %s. Its IP: %s" % (args.ssid, ip))
            print("Start our app on Lindy, then open http://%s:8080" % ip)
        elif args.command == "hotspot":
            password = await lindy.hotspot(args.state == "on")
            if args.state == "on":
                print("Lindy's hotspot is on. Password: %s. Join it, then Lindy is %s" % (password, HOTSPOT_IP))
            else:
                print("Lindy's hotspot is off.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="serial number, API version, password on/off (changes nothing)")
    sub.add_parser("wifi", help="Wi-Fi networks Lindy can see (changes nothing)")
    join = sub.add_parser("join", help="put Lindy on a Wi-Fi network")
    join.add_argument("ssid")
    hot = sub.add_parser("hotspot", help="turn Lindy's own Wi-Fi hotspot on or off")
    hot.add_argument("state", choices=["on", "off"])
    args = ap.parse_args(argv)
    try:
        asyncio.run(main_async(args))
    except BleError as e:
        raise SystemExit("Error: %s" % e)


if __name__ == "__main__":
    main()

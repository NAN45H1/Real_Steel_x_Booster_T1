"""Lindy launcher: a window on the laptop that does what Booster's app does to get started, then starts our app.

    python app/lindy_launcher.py            # Windows: or double-click app/start_lindy_launcher.cmd

1. Find Lindy: searches Bluetooth and lists the Booster robots nearby.
2. Wi-Fi: lists the networks Lindy sees; pick one, type its password, and Lindy joins it (Booster's own
   Bluetooth protocol, lindy_ble.py). The window also checks this laptop is on that network.
3. Control: logs in to Lindy (SSH), starts our app there and opens its page; Stop app / closing the window stops it.

You type the Wi-Fi password and Lindy's SSH password into the window; neither is saved. The network name,
Lindy's address, login and app code are remembered in app/lindy_launcher.json.
"""
import asyncio
import json
import queue
import socket
import subprocess
import sys
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import lindy_ble  # noqa: E402

SETTINGS = HERE / "lindy_launcher.json"
ROS_SETUP = "/opt/booster/BoosterRos2Interface/install/setup.bash"
DEFAULTS = {"ssid": "Dm", "ip": "172.20.10.3", "user": "booster", "code": "123456", "robot": ""}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def load_settings():
    try:
        return {**DEFAULTS, **json.loads(SETTINGS.read_text())}
    except (OSError, ValueError):
        return dict(DEFAULTS)


def port_open(ip, port, timeout=0.6):
    try:
        with socket.create_connection((ip, port), timeout):
            return True
    except OSError:
        return False


def my_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # picks the Wi-Fi route; sends nothing
        return s.getsockname()[0]
    finally:
        s.close()


def laptop_wifi():
    """The Wi-Fi network this laptop is on (Windows), or ''."""
    try:
        out = subprocess.run(["netsh", "wlan", "show", "interfaces"], capture_output=True, text=True,
                             creationflags=NO_WINDOW).stdout
    except OSError:
        return ""
    for line in out.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "SSID":
            return value.strip()
    return ""


async def scan_robots(seconds=8.0):
    """[(name, address, rssi)] of the Booster robots in Bluetooth range, strongest first."""
    from bleak import BleakScanner
    found = await BleakScanner.discover(timeout=seconds, return_adv=True)
    robots = [(d.name or adv.local_name or "Booster robot", d.address, adv.rssi) for d, adv in found.values()
              if lindy_ble.SERVICES & {u.lower() for u in adv.service_uuids}
              or (d.name or "").startswith(lindy_ble.NAME)]
    return sorted(robots, key=lambda r: -r[2])


async def with_robot(address, job):
    """Connect to the robot at this Bluetooth address and run job(lindy_ble.Lindy)."""
    from bleak import BleakClient
    async with BleakClient(address, timeout=20.0) as client:
        link = lindy_ble.BleakLink(client)
        await link.start()
        return await job(lindy_ble.Lindy(link))


class Launcher:
    def __init__(self, root):
        self.root = root
        self.q = queue.Queue()
        self.ssh = self.chan = None
        s = load_settings()
        root.title("Lindy")
        root.minsize(640, 560)
        pad = {"padx": 6, "pady": 3}

        # 1. Find Lindy -------------------------------------------------------------------------------------------
        f1 = ttk.LabelFrame(root, text="1. Find Lindy (Bluetooth: laptop next to Lindy)")
        f1.grid(row=0, column=0, sticky="nsew", padx=8, pady=4)
        self.scan_btn = ttk.Button(f1, text="Search Bluetooth", command=self.scan)
        self.scan_btn.grid(row=0, column=0, sticky="w", **pad)
        self.robot_note = ttk.Label(f1, text="")
        self.robot_note.grid(row=0, column=1, sticky="w", **pad)
        self.robots = self._table(f1, 1, ("Robot", "Bluetooth address", "Signal"), (220, 180, 70), 3)
        self.robots.bind("<<TreeviewSelect>>", lambda e: self._robot_picked())
        self.robot_addr = s["robot"]

        # 2. Wi-Fi ------------------------------------------------------------------------------------------------
        f2 = ttk.LabelFrame(root, text="2. Lindy's Wi-Fi")
        f2.grid(row=1, column=0, sticky="nsew", padx=8, pady=4)
        self.nets_btn = ttk.Button(f2, text="Show networks Lindy sees", command=self.networks)
        self.nets_btn.grid(row=0, column=0, sticky="w", **pad)
        self.laptop_note = ttk.Label(f2, text="")
        self.laptop_note.grid(row=0, column=1, columnspan=2, sticky="w", **pad)
        self.nets = self._table(f2, 1, ("Network", "Signal", "Lock", "Lindy"), (240, 70, 70, 90), 5)
        self.nets.bind("<<TreeviewSelect>>", lambda e: self._net_picked())
        self.ssid = self._field(f2, 2, "Network", s["ssid"])
        self.wifi_pw = self._field(f2, 3, "Wi-Fi password", "", secret=True)
        self.join_btn = ttk.Button(f2, text="Connect Lindy to this network", command=self.join)
        self.join_btn.grid(row=4, column=1, sticky="w", **pad)

        # 3. Control ----------------------------------------------------------------------------------------------
        f3 = ttk.LabelFrame(root, text="3. Control Lindy (our app)")
        f3.grid(row=2, column=0, sticky="nsew", padx=8, pady=4)
        self.ip = self._field(f3, 0, "Lindy's address", s["ip"])
        self.find_btn = ttk.Button(f3, text="Find on Wi-Fi", command=self.find)
        self.find_btn.grid(row=0, column=2, sticky="w", **pad)
        self.user = self._field(f3, 1, "Login", s["user"])
        self.ssh_pw = self._field(f3, 2, "Lindy's password", "", secret=True)
        self.code = self._field(f3, 3, "App code", s["code"])
        row = ttk.Frame(f3)
        row.grid(row=4, column=0, columnspan=3, sticky="w", **pad)
        self.start_btn = ttk.Button(row, text="Start and control", command=self.start)
        self.stop_btn = ttk.Button(row, text="Stop app", command=self.stop, state="disabled")
        self.open_btn = ttk.Button(row, text="Open control page", command=self.open_page)
        self.update_btn = ttk.Button(row, text="Copy new version to Lindy", command=self.update)
        for b in (self.start_btn, self.stop_btn, self.open_btn, self.update_btn):
            b.pack(side="left", padx=3)
        self.skills_btn = ttk.Button(f3, text="Set up our skills on Lindy (once)", command=self.setup_skills)
        self.skills_btn.grid(row=6, column=0, columnspan=2, sticky="w", **pad)
        ttk.Label(f3, text="Needed for our motions, live follow and arm follow; Lindy needs internet.",
                  foreground="#666").grid(row=7, column=0, columnspan=3, sticky="w", **pad)
        ttk.Label(f3, text="Before driving: emergency stop released, Lindy in the gantry, remote in hand.",
                  foreground="#a40").grid(row=5, column=0, columnspan=3, sticky="w", **pad)

        self.log = tk.Text(root, height=9, state="disabled", font=("Consolas", 9))
        self.log.grid(row=3, column=0, sticky="nsew", padx=8, pady=4)
        root.rowconfigure(3, weight=1)
        root.columnconfigure(0, weight=1)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self._drain)
        self.refresh_laptop()

    def _field(self, parent, row, label, value, secret=False):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=3)
        var = tk.StringVar(value=value)
        ttk.Entry(parent, textvariable=var, width=32, show="•" if secret else "").grid(
            row=row, column=1, sticky="w", padx=6, pady=3)
        return var

    def _table(self, parent, row, columns, widths, height):
        t = ttk.Treeview(parent, columns=columns, show="headings", height=height, selectmode="browse")
        for c, w in zip(columns, widths):
            t.heading(c, text=c, anchor="w")
            t.column(c, width=w, anchor="w")
        t.grid(row=row, column=0, columnspan=3, sticky="ew", padx=6, pady=3)
        parent.columnconfigure(2, weight=1)
        return t

    # -- log, threads ----------------------------------------------------------------------------------------------
    def say(self, text):
        self.q.put(text if text.endswith("\n") else text + "\n")

    def ui(self, fn):
        """Run fn on Tk's thread: background threads must not touch the window."""
        self.q.put(fn)

    def _drain(self):
        chunks = []
        while not self.q.empty():
            item = self.q.get()
            if callable(item):
                item()
            else:
                chunks.append(item)
        if chunks:
            self.log.configure(state="normal")
            self.log.insert("end", "".join(chunks))
            self.log.see("end")
            self.log.configure(state="disabled")
        self.root.after(100, self._drain)

    def background(self, fn, *buttons):
        for b in buttons:
            b.configure(state="disabled")

        def run():
            try:
                fn()
            except Exception as e:  # shown in the window, never a silent failure
                self.say("Error: %s" % (e or type(e).__name__))
            finally:
                for b in buttons:
                    self.ui(lambda b=b: b.configure(state="normal"))
        threading.Thread(target=run, daemon=True).start()

    def save(self):
        data = {"ssid": self.ssid.get().strip(), "ip": self.ip.get().strip(), "user": self.user.get().strip(),
                "code": self.code.get().strip(), "robot": self.robot_addr}
        try:
            SETTINGS.write_text(json.dumps(data, indent=1))
        except OSError:
            pass

    def refresh_laptop(self):
        def work():
            net = laptop_wifi()
            self.ui(lambda: self.laptop_note.configure(
                text="This laptop is on: %s" % (net or "no Wi-Fi")))
        threading.Thread(target=work, daemon=True).start()

    # -- 1. find Lindy over Bluetooth ------------------------------------------------------------------------------
    def scan(self):
        def work():
            self.say("Searching Bluetooth for Booster robots (8 s)...")
            robots = asyncio.run(scan_robots())

            def show():
                self.robots.delete(*self.robots.get_children())
                for name, address, rssi in robots:
                    self.robots.insert("", "end", iid=address, values=(name, address, "%d dBm" % rssi))
                if robots:
                    pick = self.robot_addr if self.robot_addr in [r[1] for r in robots] else robots[0][1]
                    self.robots.selection_set(pick)
            self.ui(show)
            self.say("Found %d robot(s)." % len(robots) if robots else
                     "No Booster robot found. Is Lindy on, and this laptop's Bluetooth on and near it?")
        self.background(work, self.scan_btn)

    def _robot_picked(self):
        sel = self.robots.selection()
        if sel:
            self.robot_addr = sel[0]
            self.robot_note.configure(text="Using: %s" % self.robots.item(sel[0])["values"][0])
            self.save()

    def _need_robot(self):
        if not self.robot_addr:
            self.say("Press 'Search Bluetooth' and pick Lindy first.")
            return False
        return True

    # -- 2. Wi-Fi --------------------------------------------------------------------------------------------------
    def networks(self):
        if not self._need_robot():
            return
        address = self.robot_addr
        self.refresh_laptop()

        def work():
            self.say("Asking Lindy which networks it sees...")
            nets = asyncio.run(with_robot(address, lambda lindy: lindy.wifi()))
            nets.sort(key=lambda w: (not w["connected"], -w["signal"]))

            def show():
                self.nets.delete(*self.nets.get_children())
                for i, w in enumerate(nets):
                    if w["name"]:
                        self.nets.insert("", "end", iid=str(i), values=(
                            w["name"], "%d dBm" % w["signal"], "open" if w["open"] else "locked",
                            "connected" if w["connected"] else ""))
            self.ui(show)
            now = [w["name"] for w in nets if w["connected"]]
            self.say("Lindy sees %d networks; it is on: %s" % (len(nets), now[0] if now else "none"))
        self.background(work, self.nets_btn)

    def _net_picked(self):
        sel = self.nets.selection()
        if sel:
            self.ssid.set(self.nets.item(sel[0])["values"][0])

    def join(self):
        if not self._need_robot():
            return
        ssid, pw, address = self.ssid.get().strip(), self.wifi_pw.get(), self.robot_addr
        if not ssid:
            return self.say("Pick a network first.")
        self.save()

        def work():
            self.say("Connecting Lindy to %s (up to 30 s)..." % ssid)
            ip = asyncio.run(with_robot(address, lambda lindy: lindy.join(ssid, pw)))
            self.say("Lindy is on %s. Its address: %s" % (ssid, ip or "not given"))
            if ip:
                self.ui(lambda: (self.ip.set(ip), self.save()))
            net = laptop_wifi()
            self.ui(lambda: self.laptop_note.configure(text="This laptop is on: %s" % (net or "no Wi-Fi")))
            if net != ssid:
                self.say("Now put this laptop (and your phone) on %s too: Wi-Fi icon in the taskbar." % ssid)
            else:
                self.say("This laptop is on %s too. Next: step 3." % ssid)
        self.background(work, self.join_btn)

    # -- 3. our app over SSH ---------------------------------------------------------------------------------------
    def find(self):
        def work():
            mine = my_ip()
            base = mine.rsplit(".", 1)[0]
            self.say("Looking for Lindy on %s.x (this laptop is %s)..." % (base, mine))
            ips = ["%s.%d" % (base, i) for i in range(1, 255) if "%s.%d" % (base, i) != mine]
            with ThreadPoolExecutor(64) as pool:
                found = [ip for ip, ok in zip(ips, pool.map(lambda ip: port_open(ip, 22), ips)) if ok]
            if not found:
                return self.say("Lindy isn't on this laptop's Wi-Fi. Do steps 1 and 2, or join Lindy's network.")
            self.say("Found: %s" % ", ".join(found))
            self.ui(lambda: (self.ip.set(found[0]), self.save()))
        self.background(work, self.find_btn)

    def login(self):
        """The SSH details, read on Tk's thread."""
        return self.ip.get().strip(), self.user.get().strip(), self.ssh_pw.get()

    def connect(self, ip, user, pw):
        import paramiko
        if not pw:
            raise RuntimeError("type Lindy's password first")
        if not port_open(ip, 22, 3):
            raise RuntimeError("can't reach Lindy at %s: is this laptop on the same Wi-Fi? (Find on Wi-Fi)" % ip)
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self.say("Logging in to %s@%s..." % (user, ip))
        client.connect(ip, username=user, password=pw, timeout=8, allow_agent=False, look_for_keys=False)
        return client

    def run_quick(self, client, command):
        _, out, err = client.exec_command(command, timeout=60)
        text = out.read().decode(errors="replace") + err.read().decode(errors="replace")
        return out.channel.recv_exit_status(), text.strip()

    def copy_app(self, client):
        self.say("Copying our app to Lindy (code only)...")
        tar = subprocess.run(["git", "-C", str(REPO), "archive", "HEAD", "app", "training"],
                             capture_output=True, check=True, creationflags=NO_WINDOW).stdout
        sftp = client.open_sftp()
        with sftp.open("lindy_app.tar", "wb") as f:
            f.write(tar)
        sftp.close()
        status, text = self.run_quick(client, "mkdir -p ~/lindy && tar -xf ~/lindy_app.tar -C ~/lindy")
        if status != 0:
            raise RuntimeError("unpacking on Lindy failed: %s" % text)
        self.say("Copied (%d KB)." % (len(tar) // 1024))

    def start(self):
        self.save()
        code, login = self.code.get().strip(), self.login()
        page = "http://%s:8080" % login[0]

        def work():
            if self.chan is not None:
                return self.say("The app is already running from this window.")
            client = self.connect(*login)
            if self.run_quick(client, "test -f ~/lindy/app/lindy_app.py")[0] != 0:
                self.copy_app(client)  # first time on this robot
            if self.run_quick(client, "python3 -c 'import booster_robotics_sdk_python'")[0] != 0:
                self.say("Installing Booster's SDK on Lindy (once)...")
                status, text = self.run_quick(client, "python3 -m pip install --user booster_robotics_sdk_python")
                if status != 0:
                    client.close()
                    return self.say("SDK install failed:\n" + text[-800:])
            self.run_quick(client, "pkill -INT -f '[a]pp/lindy_app.py'; sleep 1")  # one left running elsewhere
            command = "cd ~/lindy && source %s && exec python3 -u app/lindy_app.py %s" % (
                ROS_SETUP, "--code %s" % code if code else "--no-code")
            chan = client.get_transport().open_session()
            chan.get_pty()
            chan.exec_command("bash -lc '%s'" % command)
            self.ssh, self.chan = client, chan
            self.ui(lambda: (self.stop_btn.configure(state="normal"), self.start_btn.configure(state="disabled")))
            self.say("Starting the app on Lindy...")
            opened = False
            while True:
                data = chan.recv(4096)
                if not data:
                    break
                text = data.decode(errors="replace").replace("\r", "")
                self.say(text.rstrip("\n"))
                if not opened and "running" in text:
                    opened = True
                    self.say("Opening %s (code %s). Phone: same Wi-Fi, same address." % (page, code or "none"))
                    webbrowser.open(page)
            self.say("The app on Lindy has stopped.")
            self.ssh = self.chan = None
            client.close()
            self.ui(lambda: (self.stop_btn.configure(state="disabled"), self.start_btn.configure(state="normal")))
        self.background(work)

    def stop(self):
        chan, client = self.chan, self.ssh
        if chan is None:
            return
        self.say("Stopping the app (Ctrl-C)...")
        try:
            chan.send("\x03")
        except OSError:
            pass

        def check():
            if self.chan is chan:  # still running 3 s later: stop it for sure
                try:
                    self.run_quick(client, "pkill -INT -f '[a]pp/lindy_app.py'")
                    chan.close()
                except Exception:
                    pass
        self.root.after(3000, lambda: threading.Thread(target=check, daemon=True).start())

    def open_page(self):
        webbrowser.open("http://%s:8080" % self.ip.get().strip())

    def update(self):
        login = self.login()

        def work():
            if self.chan is not None:
                return self.say("Stop the app first, then copy the new version.")
            client = self.connect(*login)
            try:
                self.copy_app(client)
            finally:
                client.close()
        self.background(work, self.update_btn)

    def setup_skills(self):
        """training/setup_env.py robot on Lindy: booster_deploy, the T1 models and the policy venv."""
        login = self.login()

        def work():
            if self.chan is not None:
                return self.say("Stop the app first, then set up the skills.")
            client = self.connect(*login)
            try:
                if self.run_quick(client, "test -f ~/lindy/training/setup_env.py")[0] != 0:
                    self.copy_app(client)
                self.say("Setting up our skills on Lindy (downloads; can take many minutes)...")
                chan = client.get_transport().open_session()
                chan.get_pty()
                chan.exec_command("cd ~/lindy && python3 -u training/setup_env.py robot 2>&1")
                while True:
                    data = chan.recv(4096)
                    if not data:
                        break
                    self.say(data.decode(errors="replace").replace("\r", "").rstrip("\n"))
                status = chan.recv_exit_status()
                self.say("Skills set up on Lindy." if status == 0 else
                         "Setup stopped with an error (exit %d): see above." % status)
            finally:
                client.close()
        self.background(work, self.skills_btn, self.start_btn)

    def close(self):
        if self.chan is not None:
            if not messagebox.askyesno("Lindy", "Closing stops the app on Lindy. Close?"):
                return
            try:
                self.chan.send("\x03")
                self.run_quick(self.ssh, "pkill -INT -f '[a]pp/lindy_app.py'")
            except Exception:
                pass
        self.root.destroy()


def main():
    root = tk.Tk()
    Launcher(root)
    root.mainloop()


if __name__ == "__main__":
    main()

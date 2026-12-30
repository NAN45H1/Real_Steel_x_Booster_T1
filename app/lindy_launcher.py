"""Lindy launcher: a window on the laptop that does what Booster's app does to get started, then starts our app.

    python app/lindy_launcher.py            # Windows: or double-click app/start_lindy_launcher.cmd

1. Find Lindy: searches Bluetooth and lists the Booster robots nearby.
2. Wi-Fi: lists the networks Lindy sees; pick one, type its password, and Lindy joins it (Booster's own
   Bluetooth protocol, lindy_ble.py). The window also checks this laptop is on that network.
3. Control: logs in to Lindy (SSH), starts our app there and opens its page; Stop app / closing the window stops it.
   "Start on power-on" (once) makes Lindy start our app by itself at every boot; press it again to turn that off.

You type the Wi-Fi password and Lindy's SSH password into the window; neither is saved. The network name,
Lindy's address, login and app code are remembered in app/lindy_launcher.json.
"""
import asyncio
import json
import queue
import re
import secrets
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
import lindy_add_policy  # noqa: E402
import lindy_ble  # noqa: E402

SETTINGS = HERE / "lindy_launcher.json"
ROS_SETUP = "/opt/booster/BoosterRos2Interface/install/setup.bash"
DEFAULTS = {"ssid": "", "ip": "", "user": "booster", "code": "", "robot": ""}
OLD_CODE = "123456"  # the default until 2026-12: public in our repos, so never used again
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
AUTOSTART_DELAY = 30  # s after boot: Booster's own services come up first
AUTOSTART_TAG = "# lindy app autostart"


def autostart_script(code):
    """~/lindy/autostart.sh: wait for Booster's services, then our app, its output in app/logs/autostart.log."""
    return ("#!/bin/bash\n"
            "sleep %d\n"
            "cd ~/lindy && mkdir -p app/logs\n"
            "source %s\n"
            "exec python3 -u app/lindy_app.py %s >> app/logs/autostart.log 2>&1\n"
            % (AUTOSTART_DELAY, ROS_SETUP, "--code %s" % code if code else "--no-code"))


def autostart_on_command():
    """Shell command: add the @reboot line to the user's crontab (once)."""
    line = "@reboot bash ~/lindy/autostart.sh %s" % AUTOSTART_TAG
    return "(crontab -l 2>/dev/null | grep -v '%s'; echo '%s') | crontab -" % (AUTOSTART_TAG, line)


AUTOSTART_OFF = "crontab -l 2>/dev/null | grep -v '%s' | crontab -" % AUTOSTART_TAG
AUTOSTART_IS_ON = "crontab -l 2>/dev/null | grep -q '%s'" % AUTOSTART_TAG
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")  # terminal colour / redraw codes, shown as junk in the window


def load_settings():
    """The saved settings. On the first start, or if the old public code was saved, a new random code is made."""
    try:
        saved = json.loads(SETTINGS.read_text())
    except (OSError, ValueError):
        saved = {"code": OLD_CODE}
    if saved.get("code", OLD_CODE) == OLD_CODE:
        saved["code"] = "%06d" % secrets.randbelow(10 ** 6)
    return {**DEFAULTS, **saved}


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
        self.robot_addr = s["robot"]
        root.title("Lindy launcher")
        pad = {"padx": 6, "pady": 3}

        wifi = ttk.LabelFrame(root, text="1. Lindy on Wi-Fi (Bluetooth, laptop next to Lindy)")
        wifi.grid(row=0, column=0, sticky="ew", padx=8, pady=6)
        ttk.Label(wifi, text="Network").grid(row=0, column=0, sticky="w", **pad)
        self.ssid = tk.StringVar(value=s["ssid"])
        self.ssid_box = ttk.Combobox(wifi, textvariable=self.ssid, width=30)
        self.ssid_box.grid(row=0, column=1, sticky="w", **pad)
        self.nets_btn = ttk.Button(wifi, text="Networks Lindy sees", command=self.networks)
        self.nets_btn.grid(row=0, column=2, sticky="w", **pad)
        self.wifi_pw = self._field(wifi, 1, "Wi-Fi password", "", secret=True)
        self.join_btn = ttk.Button(wifi, text="Put Lindy on this Wi-Fi", command=self.join)
        self.join_btn.grid(row=2, column=1, sticky="w", **pad)
        self.laptop_note = ttk.Label(wifi, text="", foreground="#666")
        self.laptop_note.grid(row=3, column=0, columnspan=3, sticky="w", **pad)

        app = ttk.LabelFrame(root, text="2. Our app on Lindy (SSH)")
        app.grid(row=1, column=0, sticky="ew", padx=8, pady=6)
        self.ip = self._field(app, 0, "Lindy's address", s["ip"])
        self.find_btn = ttk.Button(app, text="Find Lindy", command=self.find)
        self.find_btn.grid(row=0, column=2, **pad)
        self.user = self._field(app, 1, "Login", s["user"])
        self.ssh_pw = self._field(app, 2, "Lindy's password", "", secret=True)
        self.code = self._field(app, 3, "App code", s["code"])
        row = ttk.Frame(app)
        row.grid(row=4, column=0, columnspan=3, sticky="w", **pad)
        self.start_btn = ttk.Button(row, text="Start app", command=self.start)
        self.stop_btn = ttk.Button(row, text="Stop app", command=self.stop, state="disabled")
        self.open_btn = ttk.Button(row, text="Open app", command=self.open_page)
        self.update_btn = ttk.Button(row, text="Copy new version to Lindy", command=self.update)
        self.skills_btn = ttk.Button(row, text="Set up skills (once)", command=self.setup_skills)
        self.boot_btn = ttk.Button(row, text="Start on power-on (on / off)", command=self.autostart)
        for b in (self.start_btn, self.stop_btn, self.open_btn, self.update_btn, self.skills_btn, self.boot_btn):
            b.pack(side="left", padx=3)
        self.add_btn = ttk.Button(app, text="Add policy...", command=self.add_policy)
        self.add_btn.grid(row=6, column=0, sticky="w", **pad)
        ttk.Label(app, text="Pick a trained policy folder: it is copied in, checked, and sent to Lindy "
                  "(if Lindy's password is typed).", foreground="#666").grid(row=6, column=1, columnspan=2, sticky="w", **pad)
        ttk.Label(app, text="Before driving: emergency stop released, Lindy in the gantry, remote in hand.",
                  foreground="#a40").grid(row=5, column=0, columnspan=3, sticky="w", **pad)

        self.save()  # keeps a newly made code

        self.log = tk.Text(root, height=16, width=90, state="disabled", font=("Consolas", 9))
        self.log.grid(row=2, column=0, sticky="nsew", padx=8, pady=6)
        root.rowconfigure(2, weight=1)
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

    # -- 1. Wi-Fi over Bluetooth -----------------------------------------------------------------------------------
    def ble(self, job):
        """Run job(lindy) on Lindy over Bluetooth: the robot used last time, else the nearest one found."""
        async def go():
            if self.robot_addr:
                try:
                    return await with_robot(self.robot_addr, job)
                except Exception:
                    self.say("Lindy isn't at its last Bluetooth address; searching...")
            self.say("Searching Bluetooth for Lindy (8 s)...")
            robots = await scan_robots()
            if not robots:
                raise RuntimeError("no Booster robot found. Is Lindy on, and this laptop's Bluetooth on?")
            name, self.robot_addr, rssi = robots[0]
            self.say("Found %s, signal %d dBm." % (name, rssi))
            self.ui(self.save)
            return await with_robot(self.robot_addr, job)
        return asyncio.run(go())

    def networks(self):
        self.refresh_laptop()

        def work():
            self.say("Asking Lindy which networks it sees...")
            nets = sorted(self.ble(lambda lindy: lindy.wifi()), key=lambda w: (not w["connected"], -w["signal"]))
            names = list(dict.fromkeys(w["name"] for w in nets if w["name"]))
            now = [w["name"] for w in nets if w["connected"]]
            self.say("Lindy sees %d networks and is on: %s. Pick one in the Network list." % (
                len(names), now[0] if now else "none"))
            self.ui(lambda: self.ssid_box.configure(values=names))
        self.background(work, self.nets_btn, self.join_btn)

    def join(self):
        ssid, pw = self.ssid.get().strip(), self.wifi_pw.get()
        if not ssid:
            return self.say("Pick or type the network first.")
        self.save()

        def work():
            self.say("Putting Lindy on %s (up to 30 s)..." % ssid)
            ip = self.ble(lambda lindy: lindy.join(ssid, pw))
            self.say("Lindy is on %s. Its address: %s" % (ssid, ip or "not given"))
            if ip:
                self.ui(lambda: (self.ip.set(ip), self.save()))
            net = laptop_wifi()
            self.ui(lambda: self.laptop_note.configure(text="This laptop is on: %s" % (net or "no Wi-Fi")))
            self.say("This laptop is on %s too. Next: Start app." % ssid if net == ssid else
                     "Now put this laptop (and your phone) on %s too: Wi-Fi icon in the taskbar." % ssid)
        self.background(work, self.join_btn, self.nets_btn)

    # -- 2. our app over SSH ---------------------------------------------------------------------------------------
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
        if not ip:
            raise RuntimeError("Type Lindy's address, or press Find Lindy.")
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
        tar = subprocess.run(["git", "-C", str(REPO), "archive", "HEAD", "app", "training",
                              "inspire_hand_ros2"],  # the hand drivers (Follow me with hands, arms)
                             capture_output=True, check=True, creationflags=NO_WINDOW).stdout
        sftp = client.open_sftp()
        with sftp.open("lindy_app.tar", "wb") as f:
            f.write(tar)
        sftp.close()
        status, text = self.run_quick(
            client, "mkdir -p ~/lindy && tar -xf ~/lindy_app.tar -C ~/lindy && rm -f ~/lindy_app.tar")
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
                # A setup left running (e.g. the window was closed) would fight this one over the same venv.
                self.run_quick(client, "pkill -f '[s]etup_env.py robot'; pkill -f '[r]obot-venv/bin/python -m pip'; sleep 1")
                self.copy_app(client)  # the newest setup_env.py
                status, text = self.run_quick(client, "python3 -m pip cache purge")
                self.say("Emptied pip's download cache on Lindy (%s)." % (text.splitlines()[-1] if text else "done"))
                self.say("Setting up our skills on Lindy (downloads; a few minutes)...")
                chan = client.get_transport().open_session()
                chan.get_pty()
                chan.exec_command("cd ~/lindy && PIP_PROGRESS_BAR=off python3 -u training/setup_env.py robot 2>&1")
                while True:
                    data = chan.recv(4096)
                    if not data:
                        break
                    text = ANSI.sub("", data.decode(errors="replace")).replace("\r", "")
                    self.say(text.rstrip("\n"))
                status = chan.recv_exit_status()
                self.say("Skills set up on Lindy." if status == 0 else
                         "Setup stopped with an error (exit %d): see above." % status)
            finally:
                client.close()
        self.background(work, self.skills_btn, self.start_btn)

    def add_policy(self):
        """lindy_add_policy.py from the window: pick the folder (and a test take for follow-me), then all of it."""
        from tkinter import filedialog, simpledialog
        src = filedialog.askdirectory(title="The trained policy folder (policy.pt in it)")
        if not src:
            return
        src = Path(src)
        try:
            kind = lindy_add_policy.kind(src)
        except ValueError as e:
            return self.say("Error: %s" % e)
        name = simpledialog.askstring("Add policy", "Name in the app:", initialvalue=src.name, parent=self.root)
        if not name:
            return
        replace = False
        if (lindy_add_policy.POLICIES / name).exists() and (lindy_add_policy.POLICIES / name).resolve() != src.resolve():
            if not messagebox.askyesno("Add policy", "A policy called %s is already there. Replace it?" % name):
                return
            replace = True
        take = None
        if kind == "follow":
            take = filedialog.askopenfilename(
                title="Follow-me check: a suit take it never trained on (Cancel = keep its own check)",
                filetypes=[("Suit take", "*.jsonl"), ("All files", "*.*")])
            take = Path(take) if take else None
        ip, user, pw = self.login()
        lindy = (ip, user, pw) if pw else None
        if lindy is None:
            self.say("No password for Lindy typed: adding it on this computer only. Add it again with the password "
                     "to send it to Lindy.")

        def work():
            lindy_add_policy.add(src, name, take, replace, self.say, lindy)
        self.background(work, self.add_btn)

    def autostart(self):
        """Turn 'our app starts by itself when Lindy boots' on, or off if it is on (a line in Lindy's crontab)."""
        self.save()
        code, login = self.code.get().strip(), self.login()

        def work():
            client = self.connect(*login)
            try:
                if self.run_quick(client, "command -v crontab")[0] != 0:
                    return self.say("Lindy has no crontab, so the app can't start by itself there.")
                if self.run_quick(client, AUTOSTART_IS_ON)[0] == 0:
                    status, text = self.run_quick(client, AUTOSTART_OFF)
                    return self.say("Start on power-on is OFF: start the app from here again." if status == 0 else
                                    "Turning it off failed: %s" % text)
                self.copy_app(client)
                sftp = client.open_sftp()
                with sftp.open("lindy/autostart.sh", "w") as f:
                    f.write(autostart_script(code))
                sftp.chmod("lindy/autostart.sh", 0o755)
                sftp.close()
                status, text = self.run_quick(client, autostart_on_command())
                if status != 0:
                    return self.say("Turning it on failed: %s" % text)
                self.say("Start on power-on is ON. From now on: turn Lindy on, wait about a minute, open "
                         "http://%s:8080 (code %s). Press the button again to turn it off." % (login[0], code or "none"))
            finally:
                client.close()
        self.background(work, self.boot_btn)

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

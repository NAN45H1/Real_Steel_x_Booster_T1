"""Lindy launcher: a small window on the laptop that puts Lindy on Wi-Fi (Bluetooth) and starts our app on Lindy (SSH).

    python app/lindy_launcher.py

You type the hotspot password and Lindy's SSH password into the window; neither is saved. The network name,
Lindy's address and the app code are remembered in app/lindy_launcher.json.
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
SETTINGS = HERE / "lindy_launcher.json"
ROS_SETUP = "/opt/booster/BoosterRos2Interface/install/setup.bash"
DEFAULTS = {"ssid": "Dm", "ip": "172.20.10.3", "user": "booster", "code": "123456"}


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


class Launcher:
    def __init__(self, root):
        self.root = root
        self.log_q = queue.Queue()
        self.ssh = self.chan = None
        s = load_settings()
        root.title("Lindy launcher")
        root.resizable(True, True)
        pad = {"padx": 6, "pady": 3}

        wifi = ttk.LabelFrame(root, text="1. Lindy on Wi-Fi (Bluetooth, laptop next to Lindy)")
        wifi.grid(row=0, column=0, sticky="ew", padx=8, pady=6)
        self.ssid = self._field(wifi, 0, "Hotspot name", s["ssid"])
        self.wifi_pw = self._field(wifi, 1, "Hotspot password", "", secret=True)
        self.join_btn = ttk.Button(wifi, text="Put Lindy on this Wi-Fi", command=self.join)
        self.join_btn.grid(row=2, column=1, sticky="w", **pad)
        ttk.Label(wifi, text="Only needed if Lindy isn't on the hotspot yet.", foreground="#666").grid(
            row=3, column=0, columnspan=2, sticky="w", **pad)

        app = ttk.LabelFrame(root, text="2. Our app on Lindy (SSH)")
        app.grid(row=1, column=0, sticky="ew", padx=8, pady=6)
        self.ip = self._field(app, 0, "Lindy's address", s["ip"])
        ttk.Button(app, text="Find Lindy", command=self.find).grid(row=0, column=2, **pad)
        self.user = self._field(app, 1, "Login", s["user"])
        self.ssh_pw = self._field(app, 2, "Lindy's password", "", secret=True)
        self.code = self._field(app, 3, "App code", s["code"])
        row = ttk.Frame(app)
        row.grid(row=4, column=0, columnspan=3, sticky="w", **pad)
        self.start_btn = ttk.Button(row, text="Start app", command=self.start)
        self.stop_btn = ttk.Button(row, text="Stop app", command=self.stop, state="disabled")
        self.open_btn = ttk.Button(row, text="Open app", command=self.open_page)
        self.update_btn = ttk.Button(row, text="Copy new version to Lindy", command=self.update)
        for b in (self.start_btn, self.stop_btn, self.open_btn, self.update_btn):
            b.pack(side="left", padx=3)
        ttk.Label(app, text="Before driving: emergency stop released, Lindy in the gantry, remote in hand.",
                  foreground="#a40").grid(row=5, column=0, columnspan=3, sticky="w", **pad)

        self.log = tk.Text(root, height=16, width=90, state="disabled", font=("Consolas", 9))
        self.log.grid(row=2, column=0, sticky="nsew", padx=8, pady=6)
        root.rowconfigure(2, weight=1)
        root.columnconfigure(0, weight=1)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self._drain)

    def _field(self, parent, row, label, value, secret=False):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=3)
        var = tk.StringVar(value=value)
        ttk.Entry(parent, textvariable=var, width=32, show="•" if secret else "").grid(
            row=row, column=1, sticky="w", padx=6, pady=3)
        return var

    # -- log, threads ----------------------------------------------------------------------------------------------
    def say(self, text):
        self.log_q.put(text if text.endswith("\n") else text + "\n")

    def ui(self, fn):
        """Run fn on Tk's thread: background threads must not touch the window."""
        self.log_q.put(fn)

    def _drain(self):
        chunks = []
        while not self.log_q.empty():
            item = self.log_q.get()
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
                self.say("Error: %s" % e)
            finally:
                for b in buttons:
                    self.ui(lambda b=b: b.configure(state="normal"))
        threading.Thread(target=run, daemon=True).start()

    def save(self):
        data = {"ssid": self.ssid.get(), "ip": self.ip.get().strip(), "user": self.user.get().strip(),
                "code": self.code.get().strip()}
        try:
            SETTINGS.write_text(json.dumps(data, indent=1))
        except OSError:
            pass

    # -- 1. Wi-Fi over Bluetooth -----------------------------------------------------------------------------------
    def join(self):
        ssid, pw = self.ssid.get().strip(), self.wifi_pw.get()
        if not ssid:
            return self.say("Type the hotspot name first.")
        self.save()

        def work():
            sys.path.insert(0, str(HERE))
            import lindy_ble
            from bleak import BleakClient

            async def go():
                self.say("Looking for Lindy over Bluetooth...")
                device = await lindy_ble.find()
                self.say("Found %s. Joining %s (up to 30 s)..." % (device.name, ssid))
                async with BleakClient(device) as client:
                    link = lindy_ble.BleakLink(client)
                    await link.start()
                    return await lindy_ble.Lindy(link).join(ssid, pw)
            ip = asyncio.run(go())
            self.say("Lindy joined %s. Its address: %s" % (ssid, ip))
            if ip:
                self.ui(lambda: (self.ip.set(ip), self.save()))
        self.background(work, self.join_btn)

    # -- 2. the app over SSH ---------------------------------------------------------------------------------------
    def find(self):
        def work():
            mine = my_ip()
            base = mine.rsplit(".", 1)[0]
            self.say("Looking for Lindy on %s.x (this laptop is %s)..." % (base, mine))
            ips = ["%s.%d" % (base, i) for i in range(1, 255) if "%s.%d" % (base, i) != mine]
            with ThreadPoolExecutor(64) as pool:
                found = [ip for ip, ok in zip(ips, pool.map(lambda ip: port_open(ip, 22), ips)) if ok]
            if not found:
                return self.say("No Lindy found. Are Lindy and this laptop on the same Wi-Fi?")
            self.say("Found: %s" % ", ".join(found))
            self.ui(lambda: (self.ip.set(found[0]), self.save()))
        self.background(work)

    def login(self):
        """The SSH details, read on Tk's thread."""
        return self.ip.get().strip(), self.user.get().strip(), self.ssh_pw.get()

    def connect(self, ip, user, pw):
        import paramiko
        if not pw:
            raise RuntimeError("type Lindy's password first")
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self.say("Logging in to %s@%s..." % (user, ip))
        client.connect(ip, username=user, password=pw, timeout=8, allow_agent=False, look_for_keys=False)
        return client

    def run_quick(self, client, command):
        _, out, err = client.exec_command(command, timeout=60)
        text = out.read().decode(errors="replace") + err.read().decode(errors="replace")
        return out.channel.recv_exit_status(), text.strip()

    def start(self):
        self.save()
        code, login = self.code.get().strip(), self.login()

        def work():
            if self.chan is not None:
                return self.say("The app is already running from this window.")
            client = self.connect(*login)
            status, _ = self.run_quick(client, "test -f ~/lindy/app/lindy_app.py")
            if status != 0:
                client.close()
                return self.say("The app isn't on Lindy yet: press 'Copy new version to Lindy' first.")
            self.run_quick(client, "pkill -INT -f '[a]pp/lindy_app.py'; sleep 1")  # one left running elsewhere
            command = "cd ~/lindy && source %s && exec python3 -u app/lindy_app.py %s" % (
                ROS_SETUP, "--code %s" % code if code else "--no-code")
            chan = client.get_transport().open_session()
            chan.get_pty()
            chan.exec_command("bash -lc '%s'" % command)
            self.ssh, self.chan = client, chan
            self.ui(lambda: (self.stop_btn.configure(state="normal"),
                                        self.start_btn.configure(state="disabled")))
            self.say("Starting the app on Lindy...")
            while True:
                data = chan.recv(4096)
                if not data:
                    break
                self.say(data.decode(errors="replace").replace("\r", "").rstrip("\n"))
            self.say("The app on Lindy has stopped.")
            self.ssh = self.chan = None
            client.close()
            self.ui(lambda: (self.stop_btn.configure(state="disabled"),
                                        self.start_btn.configure(state="normal")))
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
            self.say("Packing app/ and training/ (code only)...")
            tar = subprocess.run(["git", "-C", str(REPO), "archive", "HEAD", "app", "training"],
                                 capture_output=True, check=True).stdout
            client = self.connect(*login)
            try:
                sftp = client.open_sftp()
                with sftp.open("lindy_app.tar", "wb") as f:
                    f.write(tar)
                sftp.close()
                status, text = self.run_quick(client, "mkdir -p ~/lindy && tar -xf ~/lindy_app.tar -C ~/lindy")
                self.say("Copied the new version to Lindy (%d KB)." % (len(tar) // 1024) if status == 0
                         else "Unpacking on Lindy failed: %s" % text)
            finally:
                client.close()
        self.background(work, self.update_btn)

    def close(self):
        if self.chan is not None:
            if not messagebox.askyesno("Lindy launcher", "Closing stops the app on Lindy. Close?"):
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

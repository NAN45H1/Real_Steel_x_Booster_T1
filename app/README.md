# Lindy's control app

Our own phone app for Lindy, to use instead of Booster's ("Booster" / Booster OS, v1.8.3, which we read: it talks to Lindy over Booster's own private gRPC service; this app uses the public SDK). It is a web page: the app runs on Lindy (or, for
the simulator, on any PC) and any phone on the same Wi-Fi opens it in the browser. Nothing to install on the phone.

![The app driving the simulated Lindy](docs/app_walking.png)

| | Booster's app | This app |
|---|---|---|
| Modes: Damping, Prepare, Walking, Custom | yes | yes |
| Walking joystick, head, top speed settings | yes | yes (stops by itself 0.5 s after the phone stops sending) |
| Wave, handshake, get up, lie down, the 8 upper-body dances | yes | yes |
| Battery, voltage, current, tilt, every joint's angle / torque / temperature | yes | yes (Status) |
| Head camera | yes | yes, if Lindy publishes `rt/booster/camera/color/image_raw/compressed` (not checked on Lindy yet) |
| Emergency stop | wireless E-stop buttons (hardware) | STOP button: Damping mode at once, kills any running program, Damping again |
| Our trained motions (`lindy_deploy.py`) | no | Play motion, with its output on the phone |
| Live suit follow (`lindy_live.py`), arm follow (`t1_arm_follow.py`) | no | yes |
| MuJoCo simulator with Booster's walking policy, shown on the phone | no | `--sim` |
| Skill library (one robot) | yes | Skills: Booster's gestures and dances plus every policy we trained, in one list |
| Wi-Fi setup | over Bluetooth | over Bluetooth with Booster's own protocol (`lindy_ble.py`, from a laptop), and a Wi-Fi panel on the page |
| Logs | upload to Booster | Logs panel: every program's output, download as a zip |
| PC | no | same page in a PC browser: two columns, W A S D / Q E to walk, Esc is STOP |
| Firmware updates, joint zero calibration, agents, action teaching, group control | yes | no: keep Booster's app for these (Booster's private API) |

## Try it on the PC first (simulator)

```powershell
python training/setup_env.py sim
python app/lindy_app.py --sim
```

It prints an address like `http://192.168.1.20:8080` and a 6-digit code. Open the address on your phone (same
Wi-Fi as the PC; allow Python through the Windows firewall if it asks) and type the code once.

In the simulator, walking and standing run Booster's own trained T1 walking policy (`t1_walk.pt` from
booster_deploy) in MuJoCo, so the joystick moves a real physics robot. Prepare and Custom stand on that same
policy. Damping lets Lindy fall; **Reset sim** stands it up again. Play motion runs a trained motion policy in
the same simulation and goes back to Walking at the end. Wave, handshake, get up, lie down and the dances are
built into Lindy's firmware, so they only show on the real robot. Live follow opens `lindy_live.py --sim`'s
own window on the PC; arm follow opens `lindy_viewer`.

## On Lindy

Once, on Lindy:

```bash
pip install booster_robotics_sdk_python --user
python3 training/setup_env.py robot        # for Play motion and live follow
```

Each time:

```bash
source /opt/booster/BoosterRos2Interface/install/setup.bash
python3 app/lindy_app.py
```

Open the printed address on the phone. Lindy's Wi-Fi address is shown in Booster's app.

How our programs run from the phone:
1. Lindy in the gantry, remote in hand. Tick the safety box (a program won't start without it).
2. Set "Stop after" (5 s for first runs) and press **Play motion** (or **Follow me live**). The app answers the
   program's `yes` prompt; its output shows on the phone.
3. On the remote: **X** for Custom mode, then **A** to start, exactly as when the program runs from a terminal.
   If the remote doesn't reach the program, the page's **x** and **r** buttons are the same keys typed in its
   terminal (the app runs it in one on Lindy). **Send Enter** answers the program's other prompts (live follow's
   calibration).
   On firmware older than 1.7.2, booster_deploy can't run (it needs `booster_rpc_service`), so Play motion runs
   `training/lindy_sdk_deploy.py --go` instead: the same policies through Booster's public SDK, and one press:
   the safety box is the yes, then Custom mode, the prepare pose, 1 s still, the policy, back to Walking. No
   keys. First test on a new firmware, from a terminal on Lindy:
   `python3 training/lindy_sdk_deploy.py --hold-only 5` (Custom mode, prepare pose, back; no policy).
4. **Stop program** is Ctrl-C: the program hands Lindy back its own way (Walking). **STOP** is Damping at once, and Lindy stays limp: the program is killed, with no hand-back.

While a program runs, the app sends Lindy nothing but STOP: the program has the robot, with all its own checks
(approved policy only, tilt or lost state goes to Damping, joint limits).

## Start it from the laptop: the launcher window

`app/lindy_launcher.py` does all of the above from a laptop window, with no terminal, in the order Booster's app
does: you type the Wi-Fi password and Lindy's SSH password (user `booster`) into it; neither is saved.

```powershell
pip install paramiko==5.1.0 bleak==1.1.1
python app/lindy_launcher.py              # Windows: or double-click app/start_lindy_launcher.cmd
```

1. **Lindy on Wi-Fi** (Bluetooth, laptop next to Lindy): **Networks Lindy sees**, pick one, type its password,
   **Put Lindy on this Wi-Fi**. It fills in Lindy's new address and says if this laptop is on another network.
2. **Our app on Lindy** (SSH): **Start app** logs in, copies the app and installs Booster's SDK the first time,
   starts `~/lindy/app/lindy_app.py` with the code and opens its page. **Stop app** or closing the window stops
   it. **Find Lindy** looks for it if its address changed; **Copy new version to Lindy** sends this checkout's
   committed `app/` and `training/`; **Set up skills (once)** runs `training/setup_env.py robot` on Lindy.

If every joint reads 0 on the page, Lindy's emergency stop is pressed.

## Add a new policy

Press **Add policy...** in the launcher and pick the trained policy folder (`policy.pt` in it). Or:

    python app/lindy_add_policy.py <folder> [--name NAME] [--take held_out.jsonl] [--to <Lindy IP>]

It copies the folder to `training/policies/<name>`, runs its checks (a motion: `lindy_sim2sim.py check`; a
follow-me policy, i.e. no `motion.npz`: `lindy_safety_check.py` then `lindy_follow.py take` on the take you
pick, or it keeps the `follow_check.json` it came with), and, if Lindy's password is typed in the launcher,
copies it to `~/lindy/training/policies/<name>` on Lindy. "Copy new version" doesn't do that: it sends only
what is in git, and policy weights never go in git. The phone page picks the new policy up within 10 s; a
follow-me policy that hasn't passed is listed greyed out.

## Get Lindy on Wi-Fi over Bluetooth

`app/lindy_ble.py` does what Booster's app does over Bluetooth, from a laptop next to Lindy (Windows, Mac or
Linux). It speaks Booster's own Bluetooth protocol, read from their app (v1.8.3); not yet tried on Lindy.

```powershell
pip install bleak==1.1.1
python app/lindy_ble.py info             # serial number, version, robot password on/off. Changes nothing
python app/lindy_ble.py wifi             # Wi-Fi networks Lindy sees. Changes nothing
python app/lindy_ble.py join "MyWiFi"    # asks for the Wi-Fi password, prints Lindy's new IP
python app/lindy_ble.py hotspot on       # Lindy's own Wi-Fi: prints its password; Lindy is then 192.168.50.1
```

With a robot password set in Booster's app, the tool asks for it. Like Booster's app, the Wi-Fi password crosses
Bluetooth unencrypted. Then start this app on Lindy and open `http://<Lindy's IP>:8080`.

## Claude drives Lindy

`app/lindy_mcp.py` is an MCP server: Claude (Claude Code or Claude Desktop) drives Lindy through the app and
reads it back after every move as numbers: mode, tilt, every joint angle, and in the simulator its position.
Reading needs no permission: `see` (Lindy now: mode, firmware, battery, tilt, every joint) and `record` (read Lindy
up to 10 times a second for up to 10 minutes, save every reading to `app/recordings/*.csv`, and give Claude min /
mean / max of everything that changed). Driving tools: `set_mode`, `walk` (at most 5 s at a time, then it stops), `move_head`, `skills`, `do_skill`,
`reset_sim`, `stop`.

```powershell
pip install mcp==2.3.0
python app/lindy_app.py --sim --code CODE            # or on Lindy, with your code
claude mcp add lindy -- python app/lindy_mcp.py --url http://localhost:8080 --code CODE
```

Then ask Claude, for example: "stand Lindy up and walk it one metre forward".

Safety: STOP always works. On the real robot Claude can do nothing else until a person ticks **Let Claude drive**
on the page (in the simulator it is always on). Claude can never tick that box, change Wi-Fi, or tick the safety
box our programs need, and walking still stops by itself 0.5 s after the last command.

## Not yet tested on Lindy

Everything here passes in the simulator and against a fake Booster SDK; none of it has driven the real robot.
On the first session, check in order, on the gantry: status and battery show; Prepare, Walking, Damping; a
short walk; head; wave. The SDK calls are the ones in booster_robotics_sdk_python 1.6.5 (`ChangeMode`, `Move`,
`RotateHead`, `WaveHand`, `Handshake`, `Dance`, `GetUp`, `LieDown`, `GetStatus`, `GetRobotInfo`,
`B1LowStateSubscriber`, `B1BatteryStateSubscriber`); if Lindy's firmware wants an older SDK, pip install that version.

The page has no password beyond the 6-digit code; use it only on your own Wi-Fi. `--no-code` drops the code too, like
Booster's app with its robot password off: then anyone on that Wi-Fi can open the page and drive Lindy.

## Tests

```bash
external/sim-venv/bin/python -m unittest app/test_app.py app/test_ble.py    # Windows: external\sim-venv\Scripts\python
```

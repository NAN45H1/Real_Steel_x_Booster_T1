# Handover: Lindy's app and policies on the real T1 (2026-12-07)

Where things stand after the first sessions with the real robot. Read this before the next session on Lindy.

## What works on the real robot

- **Our app on Lindy** (`app/lindy_app.py`, started from the laptop's launcher): mode, battery, tilt and live
  joint angles show on the phone. Modes switch. Joint temperatures read 0 (not yet understood).
- **Wi-Fi over Bluetooth** (`app/lindy_ble.py`, the launcher's step 1): Lindy joins a phone hotspot or router.
  Lindy's own hotspot has no internet, so use a phone hotspot or a router.
- **Launcher** (`app/lindy_launcher.py`, double-click `app/start_lindy_launcher.cmd` on Windows):
  - Wi-Fi join, find Lindy, start / stop the app.
  - Copy this checkout's *committed* `app/` and `training/` to `~/lindy`.
  - Set up skills: `training/setup_env.py robot` on Lindy.
  - Passwords are typed into it and never saved.
- **Robot environment on Lindy** (`external/robot-venv`):
  - CPU PyTorch (about 100 MB). PyPI's CUDA build would be about 3.5 GB on aarch64.
  - booster_deploy's requirements, and Booster's SDK 1.6.5.

## The firmware problem, and the SDK deploy

Lindy runs firmware **v1.6.2.2**. booster_deploy (`training/lindy_deploy.py`) needs **1.7.2 or newer**:

- it switches modes through `booster_rpc_service`, which is missing on 1.6.2.2;
- it reads ROS `/low_state`, which has no data on 1.6.2.2.

Also, `joystick_ros2` crash-loops ("Package 'joy' not found"), so the remote's X / A never reach a program.

**`training/lindy_sdk_deploy.py`** runs the same trained policies through Booster's public SDK instead.

- **How it works:** booster_deploy's BeyondMimic policy and our LindyPolicy are unchanged. State comes in on
  `rt/low_state`. Joint targets go out as `LowCmd` (SERIAL), streamed at 500 Hz. `ChangeMode` switches the modes.
- **Flow:** type `yes`.
  - `x`: holds where Lindy is for 0.5 s, then Custom mode, then 1 s to the prepare pose.
  - `r`: the policy plays, then holds the last frame.
  - At the end: Walking. If refused: Prepare, then Damping.
- **Safety:** a watchdog runs from Custom entry to the end. Tilt over 0.6 rad, no state for 0.5 s, or not 23
  joints → stop sending and Damping. Joint targets are clamped to the limits. Only policies with a passing
  `check.json` run.
- **The app picks it:** Play motion uses it when Lindy's firmware is older than 1.7.2 (`app/runs.py`). With `--go`
  it is one press: tick the safety box, press Play; no yes / x / r (added after this handover).
- **First test on any new firmware**, in a terminal on Lindy:
  `python3 training/lindy_sdk_deploy.py --hold-only 5` (Custom mode and the prepare pose, no policy).
- **Tests:** `training/test_sdk_deploy.py` runs a fake SDK that drives the T1 in MuJoCo in real time. All 6 tests
  pass. Boxing's first 4 s follow the motion to 0.09 rad.
- **First real attempt:** failed before touching Lindy. The SDK had no network address. Fixed: it now uses
  `127.0.0.1`, as the app does. **Not yet run on Lindy since the fix.**

### Known risk: full boxing

The whole 35 s boxing motion does not finish in the real-time test.

- At 28.8 s the motion itself leans 22° in roll, the simulated robot overshoots to 35°, and the tilt stop fires
  (Damping).
- The earlier `lindy_sim2sim.py check` passed because it runs the sim and policy in lockstep, without delay.
- **For now:** keep boxing under `--seconds 25`.
- **Real fix:** train with motor and observation delay. mjlab has none; booster_train uses 10 to 40 ms.

## Firmware update (to 1.8.1.2)

The update downloads 4.05 GB. Every failed try in the update log was "Download failed: Timeout was reached".
The phone hotspot drops (sshd shows connection resets at the same times).

- Keep the phone screen on, the phone plugged in and near Lindy.
- Turn off Low Data Mode, check the data plan's cap.
- Or use a real router or ethernet.

After 1.8.1.2, booster_deploy's own path (`lindy_deploy.py`) should work too, and the app switches back to it.

## Facts learned on the robot

- SSH user `booster`. On a phone hotspot Lindy gets an address like 172.20.10.x; the launcher's Find Lindy scans
  for it.
- The **emergency stop pressed** makes every joint read 0 and stay still. Release it before judging the joint
  readings.
- **Camera:** the head camera is not on the computer we SSH into: no `/dev/video`, no image topic. Booster's app
  turns it on through `/VisionApiTopicReq`, and the picture goes over a private link. Not solved.
- **Programs from the app** run in a pseudo-terminal on Lindy, so single keys like x / r reach them.

## Next steps, in order

1. Copy the new version to Lindy (launcher), restart the app.
2. Lindy in the gantry: `lindy_sdk_deploy.py --hold-only 5` from a terminal. Whether 1.6.2.2 accepts Custom mode
   through the SDK is the biggest unknown.
3. Then boxing with `--seconds 5`, from the app or the terminal.
4. Finish the firmware update over a stable connection.
5. Train with action delay so the full boxing motion holds up. Then export / deploy for SuperMimic policies
   (no path yet).
6. Open: camera, joint temperatures, the remote on old firmware, the Linux-only pty test (`app/test_app.py`)
   not yet run on Lindy.

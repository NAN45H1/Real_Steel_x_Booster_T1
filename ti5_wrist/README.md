# Ti5 wrist driver

`ti5_wrist.py` drives the custom wrists' Ti5 Robot joint modules (2 per arm: upper/small CRA-RI30-40-PRO-2-101-B-2E,
lower/big CRA-RI40-52-PRO) on **their own CAN bus**, not Booster's motor bus (the Booster SDK never sees them).
New, separate files only; nothing else in the repo uses them yet.

```
python ti5_wrist/ti5_wrist.py selftest                 # fake modules: every safety path (22 checks)
python ti5_wrist/test_ti5_wrist.py                     # the same plus frame checks against the manual's examples
python ti5_wrist/ti5_wrist.py --bus fake status        # try any command on fake modules first
```

Real bus: `pip install python-can`, then `--bus <interface> --channel <ch>`, for example `--bus canalystii --channel 0`
(the Chuangxin USBCAN-II the manual's screenshots use), `--bus pcan --channel PCAN_USBBUS1`, `--bus slcan --channel COM5`,
`--bus gs_usb`, or `--bus socketcan --channel can0` on Linux. 1 Mbit/s, 120 Ω at both ends of the bus.

## Guided calibration (wrist_calibrate.py)

Steps 2 and 4-7 of the gantry procedure below, and B1-B6 of `training/WRIST_GANTRY.md`, as one guided run per
module. It asks before every move, never moves more than 3 degrees per entry or more than one step past where the
joint has been, and saves each confirmed result into `wrist_config.json` right away (so a stop halfway loses nothing).

```
python ti5_wrist/wrist_calibrate.py --bus fake calibrate left_wrist_lower      # rehearse on a fake module first
python ti5_wrist/wrist_calibrate.py --bus canalystii --channel 0 calibrate left_wrist_lower   # big motor = roll
python ti5_wrist/wrist_calibrate.py --bus canalystii --channel 0 calibrate left_wrist_upper   # small motor = pitch
python ti5_wrist/wrist_calibrate.py ... calibrate right_wrist_lower --can-id 3                 # right arm: new ids
python ti5_wrist/wrist_calibrate.py measure          # WRIST_GANTRY.md part A: lengths and hand size, typed in mm
python ti5_wrist/wrist_calibrate.py apply            # what changes in the sim model (a diff)
python ti5_wrist/wrist_calibrate.py apply --write    # write it, then: python training/lindy_arm_model.py
python ti5_wrist/test_wrist_calibrate.py             # the wizard against a fake module with hidden stops (~90 s)
```

Per joint: status (reads the gear ratio) -> hold 3 s -> +3 degrees and you say which way it went (sets `sign` so +
matches the sim model) -> you type degrees until the wrist is at the sim's zero pose, `z` (sets `zero_rad`) -> Enter
steps toward each end, `s` about 1 cm before anything touches; if it pushes on something first (lags its target by
0.03 rad or draws 40 % more of its current limit than when hanging free) it backs off and records that ->
optional 0.2 rad step test at 100 Hz. `x` at any prompt stops and disables the module.

Results: `wrist_config.json` (sign, zero, soft limits, ratio) and `calibration/<joint>.json` (+ `<joint>_step.csv`).
`apply` writes into `training/lindy_arm_model.py`'s ARM: `roll_range` / `pitch_range` (the part both arms can reach;
the model has one range per joint kind), `roll_torque` from the big motor's ratio, and the measured lengths; and
into `training/mj_env27.py`: `WRIST_KP` / `WRIST_KD` from the step fit (spring-damper with the model's own wrist
inertia, averaged over the joints tested: mj_env27 has one pair for all four). With the sign and zero set this way the
driver's angle is the sim's angle, so `lindy_wrists.ROLL_OFFSET` stays 0.

## Where the protocol comes from

Ti5's own **钛虎C1关节模组通讯使用说明 (Ti5 C1 joint module communication manual), document version 1.1.1**, from
ti5robot.com (`/file/钛虎C1关节模组通讯使用说明_1223.pdf`, 90 pages, Chinese). The CRA-…-PRO modules use the C1
driver (RobotShop's listing for the RI30-40-PRO names a "C1 Joint Module Communication Overview"). Read on 2026-12-09.

| What | Manual | Status |
|---|---|---|
| CAN 2.0, up to 1 Mbit/s, unique CAN id per module, 120 Ω terminators | 1.2, 1.2.1 | from the manual |
| Standard 11-bit frames, request and reply both on the module's CAN id | 8.2 (USB-CAN screenshot: send to id 1, reply from id 1) | **seen in a screenshot only: check with `scan`** |
| Command byte first; values int32 little-endian; DLC = 1 / 5 / 6 / 7 / 8 by command | 7.1-7.5 | from the manual |
| 1-byte reads reply `[cmd, int32]` (0x03 mode, 0x04 current mA, 0x06 speed, 0x08 position, 0x0A errors, 0x14 bus V, 0x31/0x32 temps °C, 0x35-0x37 current limits mA, 0x10-0x13/0x33/0x34 gains, 0x18/0x19/0x1A/0x1B speed/position limits, 0x64-0x66 model/versions) | 7.1 | from the manual |
| 0x02 disable (brake closes on brake modules), 0x0B clear errors: no reply | 7.1, 7.2 | from the manual |
| 0x41 (1 byte) → 8-byte reply: int16 current mA, int16 speed, int32 position | 7.1 (example `01 00 02 00 03 00 00 00` = 1 mA, 0.02 Hz, 3 counts) | from the manual |
| 0x44 + int32: position mode + target, 8-byte feedback reply; ignored if outside the module's position limits | 7.2 | from the manual |
| 0x20/0x21 current limits, 0x24/0x25 speed limits, 0x26/0x27 position limits, 0x55 = 1 position limits in every mode | 7.2 | from the manual |
| 0x29/0x2A speed P/I, 0x2B/0x2D position P/D (RAM; 0x0E saves to flash, stopped only) | 7.2, 7.1 | from the manual; **scale of the gain numbers unknown: read them first** |
| Dual-encoder position = OUTPUT shaft, 262144 counts per turn | 7.1 (0x08), 7.2 (0x70: ±131072 in ±180° mode), 7.4 (0x9D), 7.5.1 | from the manual; **check direction and scale with a 0.1 rad jog** |
| Speed fields: 0.01 Hz (0.01 rev/s) of the MOTOR side (× ratio vs output) | 7.1 (0x06), 7.5.1 | from the manual |
| Reduction ratio: 6-byte `41 40 00 00 00 00` → `41 40 int32` | 7.3 | from the manual; `status` prints it (tells 51 vs 101 for the RI40-52) |
| Error bits (bit0 software, 1 over-V >60 V, 2 under-V <16 V, 4 start-up, 5 speed fb, 6 over-current, 7 software, 16 encoder comms, 17 motor >100 °C, 18 board >90 °C, 19 driver chip/overload, 20 EtherCAT, 21 tracking) | 7.1 (0x0A), 8.2 | from the manual |
| 0x48/0x49 brake open/close (firmware 186A+) | 7.1 | from the manual; the driver doesn't use them |
| 0x59 comm-loss stop time (u16) | 7.2 | **unit not given (ms assumed); off by default, test on the gantry** |
| 8-byte force-position hybrid (MIT-style KP/KD/torque) frame packing | 7.5.2 | **not in the manual ("contact us"): not used** |

There is no explicit "enable": sending a target (0x1C/0x1D/0x1E/0x42-0x44) puts the module in that mode and it moves.
That is why the driver always sends the joint's present angle first.

The driver refuses to send commands that can break or reconfigure a module: 0x3A (electrical angle), 0x0D/0x0F
(factory reset), 0x2E (CAN id), 0x3F (bitrate), 0x53 (zero offset), 0x70/0x71 (encoder/command modes),
0x87/0x89/0x8D/0x91 (voltage/temperature alarms). Set CAN ids with Ti5's own PC tool, one module on the bus at a time.

## Safety defaults (wrist_config.json)

Placeholders until the gantry session: CAN ids 1 (upper) and 2 (lower) on the left wrist, sign +1, zero 0,
**soft limits ±0.15 rad**, **0.5 rad/s**, module current limit **35 %** of its absolute maximum, e-stop at **0.2 rad**
tracking error, **70 °C**, bus voltage outside **20-52 V**, a missing reply, or any error bit. E-stop = 0x02 to every
module (brakes close). Ctrl+C and any exception do the same. A joint found outside its soft limits at start is not
driven; `--recover` lets it move back in, never further out.

## Gantry procedure (Mike present, robot on the gantry, arm free to move, hand on the e-stop)

Do one module at a time; the other unplugged or disabled. Keep the Booster body policy OFF the whole time.

1. **Bus.** Power the modules (24-48 V). `scan --ids 1-16`: each module answers on its own id. If none answer, check
   120 Ω, bitrate (1 Mbit/s), CAN H/L swap. Two answering on one id → give one a new id with Ti5's tool.
   Put the ids in `wrist_config.json`.
2. **Status, nothing moves.** `status`: model, firmware, errors none, bus voltage, temperatures, ratio (writes down
   the RI40-52's ratio: set `ratio` to it), current/speed/position limits. Save the output.
3. **Factory gains.** `gains <joint>`: write them down. These are the module's own defaults: keep them for the first moves.
4. **Hold.** `hold --seconds 5`: the joint should not move at all (it commands where it is). Any jump → e-stop and stop
   here (direction or encoder problem).
5. **Direction and scale.** `jog <joint> 0.05` then `jog <joint> -0.05`. Mark the output with tape: 0.05 rad ≈ 2.9°.
   Wrong way → `sign: -1`. A much bigger or smaller move than 2.9° → the 262144 counts/turn assumption is wrong for
   this firmware: stop and tell Claude.
6. **Zero.** Move the wrist (jogs) to its straight/neutral pose and run `set-zero <joint>`.
7. **Limits.** Jog in 0.05 rad steps towards each end until it is about 1 cm from touching a printed part or pulling a
   cable, then `record-limit <joint> max` (or `min`). It keeps 0.05 rad of margin. A blocked joint e-stops on tracking
   error before it pushes hard (35 % current), but don't rely on that. When both ends are in, `limits_measured`
   becomes true.
8. **Speed.** Raise `max_speed_rad_s` stepwise (0.5 → 1 → 2 → 3) and jog end to end. RI30-40 tops out at ~6 rad/s
   (59 rpm at the output).
9. **Gains.** With the hand on: `hold` and push the hand gently. Too soft (sags, slow) → `set-gains <joint> --pos-p`
   +20 %; buzzing or overshoot on a jog → −20 % or more `--pos-d`. `set-gains` is RAM only (gone at power off);
   when happy, `estop` then `save-gains <joint> --write`. Note the final numbers here.
10. **Current.** Hold the hand out horizontally (worst gravity load), watch `status`'s current. Set
    `current_fraction` so the limit is ~2x that, not more than 0.8.
11. **Comm loss (optional).** Set `"comm_loss_ms": 200` under `safety`, `hold --seconds 30`, unplug the CAN cable:
    the module should stop by itself within 0.2 s. If it doesn't (unit isn't ms), set it back to 0 and tell Claude.
12. Repeat for the other module, then the right arm (add `right_wrist_upper` / `right_wrist_lower`).

Then the wrists are ready to join the policy: their axes, limits and speeds go into the sim model (lindy_robot.py's
wrist DOFs) for training.

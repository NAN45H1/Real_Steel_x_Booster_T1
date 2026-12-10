# First live follow-me run on Lindy: gantry checklist

One page for the first time Lindy follows the suit live (`training/lindy_live_run.py`, policy `general` =
iteration 133,750). Print it and tick each box. If a box can't be ticked, stop there. Nothing here needs speed.

**People:** Mike wears the suit. A **second person** stands at the gantry with the E-STOP and does nothing
else. The suit operator can't watch Lindy's feet and hold a stop at the same time.

## A. Before the day (go / no-go, as of 2026-12-09)

- [x] **Firmware.** Not needed any more: `training/lindy_live_run.py` follows the suit on Lindy's current
      firmware (1.6.2.2) through Booster's motor SDK, with `live_safety.py`'s filter. Use it, not `lindy_live.py`.
- [x] **Code on main.** `live_safety.py`, `lindy_follow.py` and `lindy_live_run.py` are on main (2026-12-09).
      Copy them to Lindy with the launcher (step C3).
- [ ] **Suit streams without Studio.** No paid seat needed: on the laptop run Rokoko's `rokoko-sdk` driver,
      then `python training/rokoko_sdk_stream.py --height <your height, m> --to <Lindy IP>:14043`. Test it once
      first in the sim rehearsal below (leave out `--to`; it sends to this laptop): its sensor-to-body mapping has not been checked on the real suit yet.
- [ ] **Arms match the policy.** Use a policy that passed its checks for Lindy's arms as they are on the day
      (stock, left custom, or both custom). The old `general` (it133,750) is for both arms custom only.
- [ ] **Hands off.** The Inspire hands are not wired yet, so use plain Follow me, not "Hands too".
- [ ] **Policy checked.** Copy `general` from the private `lindy-policies` repo to
      `training/policies/general` on the laptop. Run
      `python training/lindy_follow.py take training/policies/general <a take it never trained on>`, then
      `python training/lindy_safety_check.py training/policies/general <take>`. Both pass, so
      `follow_check.json` exists. Never commit the weights to this public repo.
- [x] **Software rehearsal (2026-12-10).** `training/lindy_rehearsal.py` runs the app's exact path (SDK
      streamer, Wi-Fi, `lindy_live_run.py --go`) in MuJoCo with 18 kinds of failure on purpose: suit dropouts,
      lag, bad sensor samples, stray packets, operator falling, app Stop, app closing. All end the way they
      should. Rerun it after any change to the live path.
- [ ] **Rehearsal in sim.** `python training/lindy_live.py training/policies/general --sim --seconds 10` with
      the real suit. Do the exact moves you plan for the robot, 3 times, no safety stops.

## B. Setup on the day

1. A stable router, not a phone hotspot. Laptop and Lindy on the same Wi-Fi (launcher step 1).
2. Gantry: the strap takes Lindy's weight if the knees buckle. The feet still rest flat on the floor. Nothing
   within arm's reach of Lindy, including people.
3. Battery charged. Lindy's own emergency stop button released (while pressed, every joint reads 0).
4. Laptop: `rokoko-sdk` driver running, then `rokoko_sdk_stream.py --height <m> --to <Lindy IP>:14043`.
5. A phone films Lindy from the side, feet in frame, for every run.

## C. Pre-checks, in order (each one passes before the next)

1. App open on the phone. It shows the mode, battery, tilt and moving joint angles.
2. Phone **E-STOP** test, with Lindy standing in the gantry: press it, Lindy goes limp into the strap. Bring
   it back up.
3. Launcher: copy the code to Lindy. Then copy the policy by hand:
   `scp -r training/policies/general booster@<Lindy IP>:~/lindy/training/policies/`
4. In a terminal on Lindy: `python3 training/lindy_sdk_deploy.py --hold-only 5`. Lindy reaches the prepare
   pose and comes back. No buzzing, no knocking.
5. Suit streaming: the streamer's two calibration poses done, and the app's Check suit shows frames arriving.

## D. The runs (stop the ladder at the first failure)

In a terminal on Lindy: `python3 training/lindy_live_run.py training/policies/general --seconds 10`
(or the app's Follow me, which runs the same with `--go` after you tick its safety box).
Type `yes`, stand still and straight, facing where Lindy faces, Enter to calibrate, then `x` (prepare pose)
and `r` (follow).

| Run | What Mike does | Length |
|---|---|---|
| 1 | Stands still | `--seconds 10` |
| 2 | Slow arm raises, one arm at a time | `--seconds 10` |
| 3 | Slow shifts of weight, small bow | `--seconds 10` |
| 4 | Slow punches | `--seconds 10` |
| 5 | Repeat the best of 1 to 4 | `--seconds 30` |

Steps, not walking, come in a later session. Ten minutes off between runs to let the motors cool.

## E. Abort criteria: E-STOP at once if

- any joint buzzes, shakes, knocks or clicks, or Lindy oscillates;
- a foot slides, lifts by surprise or rolls on its edge;
- Lindy leans into the strap, or lags so far behind the suit that it is doing something else;
- anything smells hot, or a motor housing is too hot to keep a hand on after a run;
- the second person feels unsure for any reason.

The software also stops by itself. A safety stop line in the terminal ("trunk ... off the target",
"tilted", "no suit frame") ends the run. Don't retry the same run until you know why.

## F. What to log, for every run

- Run number, time, policy (`general`, it133,750, sha256 from `follow_check.json`), `--seconds`.
- The full terminal output on Lindy: add `2>&1 | tee ~/lindy/logs/live_<run>.txt` (make the folder first).
- The side video, named the same.
- What Mike did, and how it ended: time ran out / Ctrl-C / safety stop (copy the line) / E-STOP.
- Anything heard or felt: noises, hot motors, foot slips. Battery before and after.

Send the logs and videos to the project after the session. They decide the next step on the ladder.

# Training whole-body policies for Lindy

Lindy is our Booster T1 (23 joints). This folder trains a policy that makes Lindy copy a recorded motion with its whole body and keep its balance while doing it. Training runs on an NVIDIA RTX PC. Every policy is tested on the laptop in MuJoCo before it gets anywhere near the robot.

It wraps Booster's own code rather than replacing it:
- [booster_train](https://github.com/BoosterRobotics/booster_train): BeyondMimic motion tracking on Isaac Lab, with a T1 task.
- [booster_deploy](https://github.com/BoosterRobotics/booster_deploy): runs a policy in MuJoCo or on the robot.
- [booster_assets](https://github.com/BoosterRobotics/booster_assets): robot models and a T1 dance.

The setup script downloads all three at pinned commits into `external/`, which git ignores.

```
motion CSV ──► motion .npz ──► train (hours) ──► export ──► check in MuJoCo ──► Lindy (on the gantry)
          └──────────────── NVIDIA PC ────────────────┘    └──── laptop ────┘
```

| Script | Runs on | What it does |
|---|---|---|
| `setup_env.py sim` / `gpu` / `robot` | laptop / NVIDIA PC / Lindy | Installs everything into `external/`. Safe to re-run. |
| `lindy_train.py` | NVIDIA PC | Converts a motion, trains, and exports the policy to `training/policies/<name>/`. |
| `rokoko_to_t1.py` | laptop | Records a Rokoko suit take and turns it into a T1 motion CSV ([section 3](#3-our-own-motions)). |
| `lindy_sim2sim.py` | laptop | `check` gives a pass/fail without opening a window. `watch` opens a MuJoCo window. |
| `lindy_mj_train.py` | any PC (CPU) | The same training in MuJoCo, no NVIDIA GPU needed. See [section 1b](#1b-train-in-mujoco-on-any-pc-cpu-only). |
| `lindy_follow.py` | any PC (CPU) | Pass/fail for a general policy fed a motion or a take frame by frame, as live. See [section 1c](#1c-a-general-policy-that-follows-you). |
| `lindy_live.py` | laptop (`--sim`) / Lindy | A general policy follows your suit live, in MuJoCo or on the robot. See [section 1c](#1c-a-general-policy-that-follows-you). |
| `rokoko_sdk_stream.py` | laptop | Suit -> the same stream as Studio's, through Rokoko's Device SDK: no Studio seat needed ([section 4](#streaming-without-rokoko-studio-device-sdk)). |
| `lindy_deploy.py` | Lindy | Runs a checked policy on the real robot through booster_deploy. See [section 4](#4-on-lindy). |
| `lindy_shake_guard.py` / `lindy_shake_log.py` | Lindy | Beside Booster's app: Damping when Lindy shakes while held at a lean (strap, hand); the log records joints and tilt (listen-only) to find the shaking. |

**What this is and isn't.** BeyondMimic trains **one policy per motion**: the T1 dance, a punch combo, and so on. It is the first real step: the same Isaac Lab setup, robot model, motor limits, MuJoCo check and deploy path are what the live "Real Steel" shadowing needs. Live shadowing itself needs a general tracker trained on thousands of motions. That is the next stage, and it builds on this.

## 1. On the laptop (works now, no GPU)

```powershell
python training/setup_env.py sim
python training/lindy_sim2sim.py check
python training/lindy_sim2sim.py watch
```

The setup downloads about 300 MB: CPU PyTorch, MuJoCo, and Booster's repos.

`check` runs Booster's own trained T1 dance (`t1_dance.pt`) through all 33 seconds of the motion in MuJoCo. It takes about 7 s:

```
Trunk  : lowest 0.63 m, most tilted 12 deg
Joints : 0.066 rad average distance from the motion
Result : PASS, stayed up through the whole motion in MuJoCo
```

A policy fails if it falls, if Booster's safety stop fires (trunk more than 60° off the motion), or if its joints are on average more than 0.2 rad off the motion. A policy that just stands still fails within 2 s.

In `watch`, the solid robot is the physics simulation and the see-through robot is the motion it should follow. Space pauses.

## 1b. Train in MuJoCo on any PC (CPU only)

For when there is no RTX PC (a GTX 1650 can't run Isaac Sim). `mj_env.py` is booster_train's T1
BeyondMimic task ported to MuJoCo: same observation, action scale, PD gains, 50 Hz policy, rewards,
terminations, start-state noise, pushes, friction/mass randomisation and actuator delay. So a policy
trained here is loaded by booster_deploy, `lindy_sim2sim.py` and the robot exactly like an Isaac Lab one.
Proof: Booster's own Isaac-trained `t1_dance.pt` dances the whole 33 s in this env (0.07 rad average joint
error). PPO is stable-baselines3's, one simulation per CPU core.

```powershell
python training/setup_env.py sim                                     # adds stable-baselines3 + gymnasium
python training/lindy_mj_train.py motion boxing_t1.csv --name boxing  # 50 fps T1 CSV -> training/motions/boxing.npz
python training/lindy_mj_train.py play boxing                         # watch the motion itself (no physics)
python training/lindy_mj_train.py train boxing                        # Ctrl+C stops and saves; --resume continues
python training/lindy_mj_train.py export boxing                       # -> training/policies/boxing/
python training/lindy_sim2sim.py check training/policies/boxing       # pass/fail in booster_deploy's MuJoCo
```

- A checkpoint is saved every 1M steps in `training/logs/mj/<name>/`; `export` takes the newest.
- `ep_rew_mean` going up and `ep_len_mean` getting longer (up to 500 = 10 s) mean it is learning.
- `check` runs booster_deploy's MuJoCo setup (0.002 s physics instead of training's 0.005 s), so it still
  catches a policy that only works in the exact simulator it was trained in.
- Tests: `external/sim-venv/bin/python -m unittest training/test_mj_training.py`.

**Speed, honestly.** About 1,400 env steps/s on 4 cores (measured in the cloud); a laptop with more cores
scales roughly per core. Isaac Lab on an RTX card is far faster. How many steps a clip needs
in MuJoCo is not measured yet: expect overnight runs for a short clip, and train a few seconds of a motion
(cut the CSV) before a whole 35 s take. The GPU is not used.

What is simpler than booster_train: the critic sees the same observation as the policy (no privileged
critic), start-frame sampling learns per process, the floor is flat, and there is no undesired-contact term.

## 1b+. The same training on an NVIDIA GPU (MuJoCo Warp), e.g. a GTX 1650

`mjw_env.py` runs mj_env.py's task for thousands of robots at once on the GPU with
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp); `lindy_gpu_train.py` is PPO in PyTorch with
booster_train's rsl_rl settings. Any NVIDIA card from the GTX 16 series on works (CUDA sm_75+); no RTX needed.

```powershell
python training/setup_env.py warp                                  # CUDA PyTorch + MuJoCo Warp in external/warp-venv
python training/lindy_gpu_train.py train boxing_t1                 # motions come from lindy_mj_train.py motion
python training/lindy_gpu_train.py export boxing_t1                # -> training/policies/boxing_t1/, same format
python training/lindy_sim2sim.py check training/policies/boxing_t1
```

- **Speed:** about 38,000 env steps/s with 4,096 robots on a GTX 1650 (1.6 GB of its 4 GB), against about
  2,000 on a 6-core i5. A checkpoint is saved every 250 iterations (24.6M steps) in `training/logs/mjw/<name>/`.
- **Same task as the CPU env:** it reads every constant and index map from `mj_env.TrackingEnv`.
  `test_mjw_env.py` steps both with the same random actions until the robot falls: observations agree to
  2e-3 and rewards to 1e-4 at every step (`external\warp-venv\Scripts\python.exe -m unittest training/test_mjw_env.py`).
- Differences from the CPU env: one failure histogram for start sampling shared by all robots (as in
  booster_train), the critic gets the observation without noise, and physics is float32.

## 1c. A general policy that follows you

One policy trained on a **library** of many motions instead of one. Its observation only ever holds the
target pose for *this* frame (joint angles, joint speeds, trunk orientation), which a live retargeted suit
pose gives too. So the policy that learned to follow many recorded motions can follow you, while it keeps
Lindy balanced. Nothing else changes: same env, rewards, PPO, export and robot format.

```powershell
python training/rokoko_to_t1.py record takes/walk.jsonl            # record many varied takes (section 3)
python training/rokoko_to_t1.py retarget takes/walk.jsonl           # -> training/motions/walk.csv
python training/lindy_mj_train.py motion training/motions --library general   # every .csv in it -> training/motions/general/
python training/lindy_mj_train.py train general                     # one policy for the whole library
python training/lindy_mj_train.py export general                    # -> training/policies/general/
python training/lindy_follow.py motion training/policies/general held_out.npz   # pass/fail on a motion it never saw
python training/lindy_follow.py take training/policies/general takes/new.jsonl  # a recorded take, as if live
python training/lindy_live.py training/policies/general --sim       # you, live, in a MuJoCo window
```

A pass in `lindy_follow.py` writes `follow_check.json` into the policy folder. `lindy_live.py` refuses a
policy without a passing, unchanged one. On Lindy, see [section 4](#4-on-lindy).

- In training, each episode starts at a random point of a random motion, more often where the policy
  falls (booster_train's adaptive sampling, across the whole library).
- `live_suit.py` retargets the suit frame by frame (`rokoko_to_t1.py`'s IK, about 1.3 ms a frame) after
  a 1 s calibration standing still and straight. Target joint speeds are differences to the previous frame:
  nothing looks ahead, exactly as live. Lindy starts from Booster's standing pose, as booster_deploy does.
- Proof the live path is right: Booster's trained dance policy, fed its dance frame by frame this way, from
  standing, dances all 33 s (0.07 rad). Fed a fake Rokoko take of the dance, live retargeting gives the same
  joints as retargeting the recorded take (within 0.003 rad).
- **A public library to start from: LAFAN1** (Ubisoft's mocap: walks, dances, fights, aiming, mixed
  actions; CC BY-NC-ND 4.0, so the retargeted motions stay out of git). `bvh_to_t1.py` runs its BVH clips
  through the same retargeter as the suit (each BVH joint becomes the suit bone at the same place; the
  frame where the person stands most still and straight stands in for the suit's standing calibration),
  cuts them into 10 s pieces, puts each piece's feet on the floor, and drops pieces the T1 can't do
  (trunk under 0.5 m, tilted over 45°, or both feet off the floor for over 0.3 s). Crawling, falling,
  ground and obstacle clips are skipped.
  ```powershell
  # LAFAN1's lafan1.zip, unpacked into external/lafan1/bvh/
  python training/bvh_to_t1.py external/lafan1/bvh                       # -> training/motions/lafan1_csv/
  python training/lindy_mj_train.py motion training/motions/lafan1_csv --library lafan1
  python training/lindy_gpu_train.py train lafan1
  ```
- `motion` also reads GMR's `booster_t1` `.pkl` files (github.com/YanjieZe/GMR, 23 joints), e.g. AMASS
  retargeted with GMR. AMASS needs a registration on its site. GMR uses its own T1 model, so check a few
  with `play` before training on thousands.

**What it takes.** A general tracker needs many and varied motions: walking, turning, stepping, squatting,
reaching, punching, kicking, the moves you will actually do. A policy only follows moves like the ones it
trained on. It also needs far more training than one motion. On a CPU, start with a small library of your
own takes and grow it. This is the stage where running the physics on the GPU (the GTX 1650) pays off;
that port is not written yet.

## 2. On the borrowed NVIDIA PC

**What it needs** (Isaac Sim 5.1's requirements):
- An NVIDIA **RTX** card with **16 GB+** GPU memory: RTX 4080/4090/5080/5090, RTX A5000/A6000/Ada. Cards with 8–12 GB usually work with `--envs 2048`. A100/H100/V100 do **not** work, because they have no RT cores.
- Ubuntu 22.04/24.04 or Windows 10/11.
- 32 GB RAM, about 60 GB free disk, and NVIDIA driver 580 or newer.
- `git`, plus Python 3.11. If Python isn't 3.11, install [uv](https://docs.astral.sh/uv/) and the script gets 3.11 by itself:
  - Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
  - Windows: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`

```bash
git clone https://github.com/NAN45H1/Real_Steel_x_Booster_T1.git
cd Real_Steel_x_Booster_T1
python training/setup_env.py gpu        # 30-60 min, ~20 GB download
python training/lindy_train.py check    # everything installed? CUDA visible?
```

On Ubuntu, type `python3` where these commands say `python`. `setup_env.py gpu` checks the GPU, driver, disk, and (Windows) long-path support or (Linux) glibc before downloading anything. It stops with the reason if something is wrong. You don't need to activate the environment: `lindy_train.py` switches to `external/gpu-venv` by itself.

### Smoke test first (15–30 minutes, mostly the first Isaac Sim start)

Run the whole pipeline on a tiny training run before starting a long one:

```bash
python training/lindy_train.py motion                                  # Booster's T1 dance -> training/motions/t1_dance.npz
python training/lindy_train.py train t1_dance --iterations 50 --envs 1024
python training/lindy_train.py export t1_dance
```

The first Isaac Sim start asks you to **accept NVIDIA's licence** (type `Yes`), then spends 5–10 minutes loading. After that it starts much faster. A 50-iteration policy will fail the laptop check, and that's expected. This run only proves the tools work end to end.

### The real run

```bash
python training/lindy_train.py train t1_dance             # use --envs 2048 on a card with less than 16 GB
```

- The log prints the time per iteration and an ETA. Booster's setting is 50,000 iterations.
- A checkpoint is saved every 1,000 iterations, so you can stop with **Ctrl+C** at any point and export the newest one.
- To continue later: `train t1_dance --resume`.
- Reward curves: `external/gpu-venv/bin/python -m tensorboard.main --logdir training/logs` (on Windows the Python is `external\gpu-venv\Scripts\python.exe`). If it says no module, `pip install tensorboard` into that Python first.

```bash
python training/lindy_train.py export t1_dance            # -> training/policies/t1_dance/
```

The export folder holds:
- `policy.pt` (TorchScript)
- `policy.onnx`
- `motion.npz`: the reference the policy follows.
- `info.json`: which checkpoint and iteration it came from.

It's a few MB, so commit and push it, then `git pull` on the laptop and run:

```powershell
python training/lindy_sim2sim.py check training/policies/t1_dance
python training/lindy_sim2sim.py watch training/policies/t1_dance
```

Booster ships a trained `t1_dance.pt` for the same dance, so it's the benchmark: ours should pass `check` at least as well.

Add `--dry-run` to any `lindy_train.py` command to see exactly what it would run. Anything after `--` goes to booster_train's `train.py`, for example `train t1_dance -- --seed 1`.

## 2a. Check the T1 model before Isaac Lab training (stock arms)

Booster's `T1_23dof.urdf` and `.xml` agree on masses, joint ranges and efforts, but **the URDF has no collision for
the hand ball** (the MJCF's 31 mm sphere at the end of each stock forearm). Isaac Lab loads the URDF, so there the
ball passes through objects; `fix` adds the sphere. Against the T1
datasheet the URDF's hip yaw is about 3 deg wider (-61.7..60.8 vs +-58) and its knee stops at 0 instead of -11 deg;
`t1_model.py check` lists these. Weigh what you can and put it in `training/t1_measured.json` (null keeps Booster's
value), then:

```bash
python training/t1_model.py check            # URDF vs MJCF vs datasheet vs your measurements
python training/t1_model.py fix              # -> external/booster_assets/robots/T1/T1_23dof_checked.urdf / .xml
external/gpu-venv/bin/python training/t1_to_usd.py   # NVIDIA PC: checked URDF -> usd/T1_23dof_checked.usd, read back
python -m unittest training/test_t1_model.py
```

`t1_to_usd.py` converts with booster_train's own T1 import settings and fails if any link mass or joint range
differs between the USD and the checked URDF. Gains, delays and torque/speed limits in Isaac Lab come from
booster_train's actuator models, not from these files; check those against the robot with joint step tests.

## 3. Our own motions

`lindy_train.py motion my_move.csv --fps 30` takes any motion in Booster's T1 CSV format:
- one row per frame, no header;
- root position `x y z` (m);
- root orientation quaternion `x y z w`;
- the 23 joint angles (rad) in this order: `head_yaw, head_pitch, left_shoulder_pitch, left_shoulder_roll, left_elbow_pitch, left_elbow_yaw, right_shoulder_pitch, right_shoulder_roll, right_elbow_pitch, right_elbow_yaw, waist_yaw, left_hip_pitch, left_hip_roll, left_hip_yaw, left_knee_pitch, left_ankle_pitch, left_ankle_roll`, then the same six for the right leg.

The root is the T1's `trunk` link, as in Booster's own `t1_dance.csv`.

### From a Rokoko suit take

`rokoko_to_t1.py` turns a suit take into that CSV. It runs on the laptop after `setup_env.py sim` (it needs only MuJoCo and Booster's T1 model) and takes a few seconds per minute of motion.

**1. Record.** Use the same Custom stream as arm follow (JSON, port 14043, Forward IP = this PC, Activate). Then either perform live, or play a take you already recorded in Studio, while this runs:

```powershell
python training/rokoko_to_t1.py record takes/punch.jsonl
```

Ctrl+C stops it. **Start every take standing still and straight, feet flat, for about a second.** That first frame is what the retargeter takes as "upright" for your trunk and "flat" for your feet.

**2. Retarget and look at it.**

```powershell
python training/rokoko_to_t1.py retarget takes/punch.jsonl      # -> training/motions/punch.csv, 50 fps
python training/rokoko_to_t1.py view training/motions/punch.csv  # plays it on the T1 model (no physics)
```

**3. Train it** on the NVIDIA PC: `python training/lindy_train.py motion training/motions/punch.csv --fps 50`, then `train punch` as in section 2.

**How it works.** It follows [GMR](https://github.com/YanjieZe/GMR)'s recipe: scale the human to the robot, then solve whole-body IK on the robot model.
- Your positions are scaled by the T1's leg length over yours, so steps and crouches keep their proportions.
- Pelvis position and orientation, trunk orientation, foot positions and orientations, and knee positions are IK targets on Booster's `T1_23dof.xml`, the model booster_train trains on.
- Arms use the same closed-form solver as arm follow (`t1_arms.py`): your upper-arm and forearm directions, relative to your chest.
- Joints stay inside the model's limits and move at most 10 rad/s, so a pose the T1 can't reach is clamped instead of making joints jump.
- The whole motion is lifted so the lowest sole touches the floor.

We didn't use GMR itself: it has no Rokoko input, pulls in PyTorch, SMPL-X and Redis, and its `booster_t1` robot is its own copy of the T1 (`T1_serial.xml`), not the `T1_23dof` model booster_train trains on.

**Tested** with no suit, two ways (`python -m unittest discover -s training`):
- Booster's own T1 dance, turned into a fake suit take (the robot scaled up to human size, in Rokoko's left-handed Y-up world) and retargeted back. Waist and leg joints come back within 0.03 rad on average, trunk height within 2 mm, and arms point within 3° on average.
- A real person: GMR's 35 s Xsens boxing recording, converted to the same take format. It retargets in about 2 s, with no joint jumps.

**Not checked yet (guesses):**
- The suit's bone names for the spine, legs and feet (`spine`, `neck`, `*UpLeg`, `*Leg`, `*Foot`, `*Toe`), and that `*Toe` is the ball of the foot. They come from Rokoko Studio 2.6.2; only the arm bones have been used live. If `record` says the stream has no actor with all the bones, send me the error.
- Ankle roll isn't measured: the soles are kept level sideways.
- The head isn't retargeted; it stays at 0.
- The IK weights and the 10 rad/s cap are first choices, not tuned on real takes.

Booster's dance itself bends the elbows past the limits in `T1_23dof.xml` in about half its frames. Our retargeter never does that, so its motions may look a little less extreme than Booster's.

Motions the robot can't physically do won't train, whatever the GPU. Check the result with `view` first.

## 4. On Lindy

`lindy_deploy.py` runs a policy on the real robot through Booster's booster_deploy. It runs **on Lindy** (Booster firmware 1.7.2 or newer, which has Booster's ROS 2 interface).

The order is: pass `check` on the laptop, `watch` it, then run it on Lindy on the gantry with the remote in hand. `check <folder>` writes `check.json` into the policy folder, and `lindy_deploy.py` refuses a folder without a passing `check.json`, or whose `policy.pt`/`motion.npz` changed since. Commit `check.json` with the policy.

Once, on Lindy:

```bash
git clone https://github.com/NAN45H1/Real_Steel_x_Booster_T1.git && cd Real_Steel_x_Booster_T1
python3 training/setup_env.py robot
```

Each run:

```bash
source /opt/booster/BoosterRos2Interface/install/setup.bash
python3 training/lindy_deploy.py --seconds 5                              # Booster's own T1 dance, first 5 s
python3 training/lindy_deploy.py training/policies/t1_dance --seconds 5   # ours, first 5 s
python3 training/lindy_deploy.py training/policies/t1_dance               # ours, the whole motion
```

1. Type `yes` at the safety prompt.
2. Press **X** on the remote (or `x` in the terminal): Lindy goes to Custom mode and moves to Booster's prepare pose over 1 s.
3. Press **A** (or `r`): the policy plays the motion, then holds the last frame for 2 s.
4. At the end, or on **Ctrl-C**, Booster's Walking mode takes over again.

### Streaming without Rokoko Studio (Device SDK)

Studio's livestream needs a paid seat. Rokoko's **Device SDK** (sdk.rokoko.com, needs Rokoko's SDK licence; it is
installed on the laptop) is their documented way to read the suit from your own program. It gives raw sensor
orientations, no skeleton, so `rokoko_sdk_stream.py` solves the body itself and sends the **same** Custom JSON
stream Studio would (UDP 14043). `rokoko_to_t1.py record`, `lindy_follow.py` and `lindy_live.py` don't change.

Once, with the suit on USB and Rokoko Studio closed (the SDK driver and Studio both receive the suit on port 14041;
running both at once is untested), point the suit's Wi-Fi at the laptop. From `%ROKOKO_SDK_HOME%\examples\python`:

```powershell
rokoko-sdk                                       # Rokoko's driver; leave it running in its own window
python network_configuration.py set --ssid "<Wi-Fi name>" --receiver-address auto --receiver-port 14041
```

Unplug the USB and restart the suit. Then each session:

```powershell
rokoko-sdk                                                   # window 1
python training/rokoko_sdk_stream.py --height 1.80           # window 2: your height in metres
```

It counts down twice: **stand still and straight, arms down, feet forward**, then **raise both arms straight
forward and hold**. That tells it which way you face, whatever way the sensors sit. Then it streams to this laptop;
`--to <Lindy's IP>:14043` sends it to Lindy instead. Lower your arms and start `record` / `lindy_live.py` as usual
(they still want their own second of standing straight).

What it does not do (yet): jumps and stairs (the lower foot is pinned to the floor), fingers (Smartgloves), head.
Bone lengths are average proportions of `--height`. Not yet run on the real suit.

### Following your suit live

`lindy_live.py` runs a general policy (section 1c) with the target taken live from the suit instead of a
motion file: the same booster_deploy flow and the same safety stops as `lindy_deploy.py`. Rehearse with
`--sim` on the laptop first; it runs the exact same policy code in booster_deploy's MuJoCo.

In Rokoko Studio, send the Custom stream (JSON, port 14043) to Lindy's IP address (or, without a Studio seat,
`rokoko_sdk_stream.py --to <Lindy's IP>:14043`, see above). Then on Lindy:

```bash
source /opt/booster/BoosterRos2Interface/install/setup.bash
python3 training/lindy_live.py training/policies/general --seconds 10   # first runs: hands back after 10 s
```

1. Type `yes` at the safety prompt.
2. Stand still and straight, feet flat, facing the way Lindy faces; press Enter: 1 s calibration.
3. Press **X** (or `x`): Custom mode, prepare pose. Stand the way you calibrated, then press **A** (or `r`).
4. Lindy follows you. Ctrl-C, `--seconds`, or the suit stream missing for 0.25 s hands back to Walking mode.
   Tilt over 0.6 rad, lost robot state, or the trunk more than 60° off your pose: Damping mode at once.

Not verified yet: nothing here has run on Lindy. The live retargeting runs in the policy's 50 Hz loop
(about 1.3 ms a frame on the cloud CPU; the robot's CPU is untested). Delay from suit to robot adds to
what the policy saw in training.

Start with Booster's own dance, which is the known-good policy, then ours, both with `--seconds 5` first.

**Safety, on top of booster_deploy's own** (it stops when the trunk is more than 60° off the motion):
- Every joint target stays 0.05 rad inside the joint limits in `T1_23dof.urdf`.
- If Lindy tilts more than 0.6 rad (roll or pitch), its state stops arriving for 0.5 s, or the robot doesn't report 23 joints, the policy stops at once and Lindy goes to **Damping** mode. It goes limp, so this needs the gantry.
- booster_deploy switches Lindy's mode whenever it exits, even if you Ctrl-C before pressing X.

booster_deploy's README warns that the ankles are parallel joints and that the damping used in simulation must not be copied to the motors. `lindy_deploy.py` uses booster_deploy's T1 gains, which are the robot-side values.

**Not verified yet:** nothing here has run on Lindy. The tests check the policy wrapper in MuJoCo (Booster's dance still passes with the joint limits and the hold) and the watchdog against a fake robot.

## Versions (pinned in `setup_env.py`)

| | Version |
|---|---|
| Isaac Sim | 5.1.0 (pip, Python 3.11) |
| Isaac Lab | v2.3.2, with rsl_rl |
| PyTorch (GPU PC) | 2.7.0 + CUDA 12.8 |
| booster_train | `83037fd` (2026-10-27), Booster tested it on Isaac Lab 2.3.2 / Isaac Sim 5.1.0 |
| booster_deploy | `7bb1462` (2026-09-13) |
| booster_assets | `12a9751` (2026-09-26), the same model as `lindy_viewer` |
| Laptop | PyTorch 2.9.1 CPU, MuJoCo 3.3.7 |

**Not verified yet:** nothing in section 2 has run, because there's no NVIDIA PC here. The commands follow Booster's and Isaac Lab's own instructions, and the tests check the commands and file handling, but expect to fix small things on the first real run. Section 1 runs and is tested on the laptop (`python -m unittest discover -s training`).

# Recording your own suit takes for training

About 25 minutes of you in the Rokoko suit becomes training data and a test the policy has never seen,
the same day. Recording uses the Studio-free route (Rokoko Device SDK + `rokoko_sdk_stream.py`).

## On the laptop, once

1. Start Rokoko's SDK driver (`rokoko-sdk`), suit on and connected.
2. In the repo folder: `python training/rokoko_sdk_stream.py --height 1.80` (your height).
   It asks you to stand still and straight, then raise both arms forward. Leave it running.
3. In a second terminal, record each take (one file per take):

       python training/rokoko_to_t1.py record takes/mike/walk.jsonl

   Ctrl+C ends the take. Use the names below; the folder is created for you.

### Or: record in Rokoko Studio and export

Export each take with **Skeleton options = HumanIK**, format **BVH**, named as below, then turn them into takes:

    python training/studio_bvh_to_take.py exports/*.bvh --out takes/mike

## Every take

- **Start standing still and straight, feet flat, arms down, for 2 seconds.** (The live retargeter
  calibrates on the first second.) End the same way.
- Stay on your feet: no jumping (the SDK streamer can't track it), no sitting, kneeling or floor work.
- Medium speed is better than flat out. The robot is shorter and slower than you.
- If the avatar drifts or a limb looks wrong, stop and restart `rokoko_sdk_stream.py` (recalibrate).
  Recalibrate anyway every 10 minutes. Keep away from big metal and magnets.

## The takes (about 25 min)

| Name | Length | What to do |
| --- | --- | --- |
| `walk` | 2 min | Walk forward and back, turn round, side steps, stop and start, slow and normal pace |
| `turns` | 1.5 min | Turn on the spot both ways, walk small circles and figure eights |
| `bends` | 2 min | Bend forward at the hips (slow, some deep), half squats, lean left/right, reach to the floor and back up |
| `weight` | 1.5 min | Shift weight side to side, short one-leg stands, knee lifts, small steps in every direction |
| `box_basic` | 2.5 min | Guard up; jabs, crosses, hooks, uppercuts, each side; slow first, then medium |
| `box_move` | 2.5 min | Combos while stepping in and out, slips, ducks, pivots, shuffle footwork |
| `arms` | 2 min | Arms forward, overhead, **straight out to the sides**, across the chest, circles, waves, one arm at a time |
| `arms_walk` | 1.5 min | The arm moves above while walking and turning |
| `free1`, `free2`, `free3` | 2 min each | What you would do driving Lindy live: mix of everything |
| `test_box_walk` | 1.5 min | **Held out.** Walk and box mixed, in an order you haven't done |
| `test_arms_bend` | 1.5 min | **Held out.** Arm moves with bends and turns |
| `test_free` | 1.5 min | **Held out.** Freestyle |

Takes whose names start with `test_` are never trained on: they are the exam.

## Then (on the machine that trains)

Copy `takes/mike/` there and run, from the repo (sim venv is used automatically):

    python training/suit_takes.py prepare takes/mike

It splits takes where the stream dropped out, cuts bad frames (teleporting or stretching bones,
impossible spins), retargets with the arm-flip fixes, drops 10 s pieces Lindy can't do or with a
turned-round shoulder, and writes:

- `training/motions/mike/`: your training pieces; `training/motions/lafan1_mike/`: LAFAN1 + yours
- `training/motions/mike_heldout/` and `training/motions/takes_mike/`: the held-out exams
- `training/motions/mike_report.txt`: what was kept and dropped, per take

Fine-tune from the current best (on the 5090; your clips picked 3x as often):

    python training/lindy_gpu_train.py train lafan1_mike --envs 16384 --resume \
        --start-from training/logs/mjw/lafan1/model_133750.pt --focus mike,walk3

Exams on your held-out takes, next to the usual ones:

    python training/lindy_follow.py live  <policy> training/motions/takes_mike/*.jsonl --hard
    python training/lindy_follow.py exam2 <policy> training/motions/mike_heldout/*.npz

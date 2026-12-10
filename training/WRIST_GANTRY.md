# Measuring Lindy's custom wrists (gantry procedure)

The sim model of the custom wrist and hand (`training/lindy_arm_model.py`) is built from the STLs and photos.
Some of its numbers are guesses. This sheet measures them on the real Lindy, one arm at a time. Write each
result into the place named in the right-hand column, then run `python training/lindy_arm_model.py` and
`python -m unittest training/test_lindy_arm_model.py training/test_lindy_wrists.py`.

Quicker: `python ti5_wrist/wrist_calibrate.py` walks through A and B step by step and writes the results
into these places itself (see ti5_wrist/README.md, "Guided calibration").

## Before you start

- Lindy hangs in the gantry, feet just off the floor, in **Damping** mode. No policy runs.
- Only the wrist being measured is powered. Its Ti5 driver has a **low torque limit** (about 1 Nm) and a low
  speed limit for every move below.
- Someone holds the remote's stop and keeps hands clear of the fingers and bracket.
- Have calipers, a ruler, a phone for photos, and the Ti5 tool that reads the motor's angle.

## A. With the wrist unpowered (calipers and ruler)

| # | Measure | Model's guess | Write into |
|---|---------|---------------|------------|
| A1 | Elbow bend axis (centre of the black elbow motor) to the start of the white tube, along the forearm | 45 mm | `ARM["tube_start"]` |
| A2 | Tube end (big motor's output face) to the centre of the small motor | 45.8 mm | `ARM["roll_to_pitch"]` |
| A3 | Centre of the small motor to the hand's mounting face | 46.5 mm | `ARM["pitch_to_mount"]` |
| A4 | Hand: mounting face to the knuckles; knuckles to the middle fingertip (fingers straight) | 100 mm; 80 mm | `ARM["hand_palm"]`, `ARM["hand_finger"]` |
| A5 | Hand: width across the knuckles; palm thickness | 75 mm; 35 mm | `ARM["hand_width"]`, `ARM["hand_thickness"]` |
| A6 | Big motor's full label (the gear ratio is 51 or 101) | 51 (8.3 Nm peak) | `ARM["roll_torque"]`: 8.3 at 51, 11 at 101 |
| A7 | If the hand comes off: the hand alone on a scale | 0.55 kg left, 0.83 kg right (what's left of the weighed total) | note it; the model splits the weighed total |

## B. With the wrist powered, low torque

Read every angle from the Ti5 driver, not from the policy.

| # | Do | Look for | Write into |
|---|----|----------|------------|
| B1 | Command both wrist motors to 0 | Photo from the front with the arm hanging. Which way does the palm face: forward (the side the elbow bends to), toward the body, or back? | Model has: palm faces the side the elbow bends to. If not, the angle to there goes into `lindy_wrists.ROLL_OFFSET[side]` (and tell Claude, the model's zero turns too) |
| B2 | Roll motor +0.1 rad | Seen from the hand looking back at the elbow, does the hand turn clockwise or counter-clockwise? | Model: counter-clockwise on both arms (+ is about the forearm axis pointing toward the hand) |
| B3 | Pitch motor +0.1 rad | Does the hand bend toward the palm or toward the back of the hand? | Model: toward the palm |
| B4 | Roll: step 0.05 rad at a time in each direction until a cable pulls tight or a part touches; back off 0.1 rad | The two angles | `ARM["roll_range"]` (model: -1.57 .. +1.57) |
| B5 | Pitch: the same | The two angles | `ARM["pitch_range"]` (model: -1.0 .. +1.0) |
| B6 | From 0, command a 0.2 rad step on each motor at the gains you will use, and record the driver's angle at 100 Hz or faster | Time to reach 90 %, overshoot | `mj_env27.WRIST_KP`, `WRIST_KD` (Claude fits them from the recording) |

## C. Check the suit to wrist mapping (after A and B)

1. Rokoko suit and gloves on, Studio streaming. Stand straight, arms hanging, palms facing your thighs for the
   calibration second.
2. `python training/lindy_wrists.py record takes/wrist_check.jsonl`: turn each hand palm up, palm down, bend it
   up and down, slowly, 10 s.
3. `python training/lindy_wrists.py retarget takes/wrist_check.jsonl` and send Claude the CSV. Columns 31 to 34
   are left roll, left pitch, right roll, right pitch. Palm-down to palm-up should sweep the roll over about
   3 rad; if it stops at a range end, B1's zero needs `ROLL_OFFSET`.

Nothing in this sheet runs a policy or moves any joint other than the wrist being measured.

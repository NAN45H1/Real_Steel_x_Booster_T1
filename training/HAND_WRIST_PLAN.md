# Hands and wrists: do they need a learned policy?

Short answer (2026-12-10): **no**. For live teleop, the Inspire fingers and the Ti5 wrists follow the operator
directly; the body policy only has to carry their weight, and that is a training-data question, not a new policy.

## What was measured

`training/lindy_hand_wrist_study.py`, main policy it133,750 (`policies/general`), on the 23 held-out LAFAN1 pieces,
on the custom-arm model (`lindy_arm_model.py`, wrist + Inspire hand on both arms, `mj_env27.py`). Random wrist
targets as `mj_env27` trains them, 5 seeds per piece. "Up" = trunk never below 0.40 m (the exams' fall test).

| Condition | Stayed up | Lost track* | Wrist off target |
|---|---|---|---|
| Stock-forearm mass, wrists still (control) | 23 / 23 | 4 | 0.022 rad |
| Lindy's hands (1.30 / 1.58 kg), wrists still | 22 / 23 | 5 | 0.058 rad |
| Wrists moving, capped at 1 rad/s | 113 / 115 | 21 | 0.065 rad |
| ... 2 rad/s | 112 / 115 | 22 | 0.073 rad |
| ... 3 rad/s | 111 / 115 | 22 | 0.078 rad |
| ... 5 rad/s | 113 / 115 | 21 | 0.083 rad |
| ... no cap (commanded peaks up to ~19 rad/s) | 111 / 115 | 22 | 0.088 rad |
| Holding 0.25 kg in each hand, wrists at 3 rad/s | 113 / 115 | 21 | 0.089 rad |
| 0.5 kg each | 110 / 115 | 25 | 0.102 rad |
| 1.0 kg each | 107 / 115 | 24 | 0.129 rad |
| 1.5 kg each | 103 / 115 | 26 | 0.151 rad |

\* lost track = mj_env's training stop (trunk or a hand/foot 25 cm off the motion); stricter than a fall.
Full numbers: `training/results/hand_wrist_study_2026-12-10.json`.

What it says:
- **Wrist speed doesn't matter for balance.** From 1 rad/s to uncapped, the policy stays up the same (111-113 of
  115). Roughly 0.5 kg of hand swinging on a 5-10 cm lever is small next to a 34 kg robot. Cap wrist speed for the
  hardware's sake (the Ti5 driver's 0.5 rad/s default is fine to start), not for balance.
- **The hands' weight costs a little** (23 → 22 of 23 with wrists still). The fall that appears is walk2_subject3_010.
- **Held objects start to matter at about 1 kg per hand** (-4 % of runs at 1 kg, -9 % at 1.5 kg). Up to 0.5 kg is
  free. The wrist sag grows too (0.15 rad at 1.5 kg with the guessed wrist gain KP 10; the real Ti5 loop is stiffer).
- **Fingers don't matter for balance.** Even at a generous 0.2 kg of fingers per hand whose CoM moves 5 cm on a fist,
  the whole robot's CoM moves 0.3 mm. (Inspire's published model has placeholder masses, so this is a bound, not
  a measurement.)

## The plan

1. **Fingers: direct glove → Inspire mapping** (`lindy_hands.py`, `lindy_hands_live.py`, already merged). The hand
   runs its own position loop with a force limit (`--force`, default 500 of 1000), which already stops a grip from
   crushing what it holds. No learning needed.
2. **Wrists: direct suit → Ti5 mapping** (`lindy_wrists.py` angles; the Ti5 driver's ramp, speed limit and soft
   limits on the hardware side). Not a policy output: learned wrist actions were tried and failed (`mj_env27.py`
   notes), and this study shows the body doesn't need to coordinate with them.
3. **Body policy: train with the hands' weight, not their motion.** The fine-tune that randomises wrist mass
   (0-1.3 kg per arm) is the right shape. Worth adding: an extra 0-1 kg "held object" on each hand at random, since
   that is where losses start. Wrist motion during training can stay off: it buys nothing measurable.
4. **Later, a real hand policy** only for things a glove can't do well: autonomous grasp (close until the Inspire
   force sensors read contact, then hold), or a hand camera. That is separate from teleop and waits until the hands
   are wired and a grasp task is chosen.

## Re-run

```
python training/setup_env.py sim
# policy: lindy-policies/general -> training/policies/general (private repo; not committed here)
# motions: the PC's training/motions/lafan1_heldout/*.npz
# wrist STLs: project files lindy-arm-model/*.stl -> external/lindy_wrist/
python training/lindy_hand_wrist_study.py training/policies/general training/motions/lafan1_heldout --seeds 5
```
About 7 minutes on 4 CPU cores.

# 02_dataset - takes to training motions

One job: build the training motions and held-out exams from this turn's takes.

## Inputs
- Working (this run): `../01_takes/output/run.md`
- Reference (every run): `../../_shared/rules.md`

Do NOT load: the BVH files, checkpoints, exam results from earlier turns.

## Process
1. If `../01_takes/output/check.md` is missing or not `pass`, stop.
2. Run `python training/suit_takes.py prepare takes/mike` (branch `claude/project-thread-ll7xkc`; `--feet-ahead` data is the default since 2026-12-14). It writes `motions/mike/`, `mike_heldout/`, `takes_mike/`, `lafan1_mike/` and `mike_report.txt`.
3. Copy the minutes kept and dropped, and why (tilt, trunk low, bad frames), from `mike_report.txt` into `output/run.md`.

## Outputs
- `run.md` -> `output/`

## Check
The agent that ran it reads `mike_report.txt`: `pass` when every `test_*` take landed in `mike_heldout/` and none is in `lafan1_mike/`, and no take lost more than half its length; else `fail: <take>`. Written to `output/check.md`.

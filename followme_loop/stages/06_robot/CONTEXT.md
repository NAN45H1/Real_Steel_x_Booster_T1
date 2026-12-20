# 06_robot - suit in sim, then gantry

One job: Mike runs the candidate with the suit, first in MuJoCo, then on Lindy on the gantry.

## Inputs
- Working (this run): `../05_preflight/output/run.md`
- Reference (every run): `../../_shared/rules.md`
- Reference (every run): `../../../training/FIRST_LIVE_FOLLOW_ME.md`

Do NOT load: training or exam detail; Mike needs the commands, not the history.

## Process
1. If `../05_preflight/output/check.md` is not `pass`, stop.
2. Give Mike the exact commands: `python training/lindy_live.py <policy folder> --sim` plus the live flags from `policies.md`; then on Lindy through the app's Follow me page (or `training/lindy_live_run.py --go`), gantry, `--seconds 10`, no fast running.
3. Agents never start a real-robot run. Mike runs it and says what happened.
4. Write what Mike reports (stayed up, shaking, lag, anything that broke) into `output/run.md`.

## Outputs
- `run.md` -> `output/`

## Check
Mike. He writes `pass` (and whether the candidate becomes main in `../../_shared/policies.md`) or `fail: <what happened>` into `output/check.md`. A fail sends the next turn back to 03 or 04.

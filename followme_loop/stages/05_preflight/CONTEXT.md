# 05_preflight - prove the candidate safe

One job: run every check a policy must pass before it touches Lindy.

## Inputs
- Working (this run): `../04_exam/output/exam.md`
- Reference (every run): `../../_shared/rules.md`
- Reference (every run): `../../../training/FIRST_LIVE_FOLLOW_ME.md`

Do NOT load: training logs, the score tables of losing checkpoints.

## Process
1. If `../04_exam/output/check.md` is not `pass`, stop.
2. Run `python training/lindy_safety_check.py <policy folder>`.
3. Run `python training/lindy_follow.py <policy folder>` on a held-out walk; it writes `follow_check.json` beside `policy.pt`. The app and runner refuse a policy whose `follow_check.json` doesn't match its `policy.pt`.
4. Run the fault scenarios: `python training/lindy_rehearsal.py --arms stock` and the live replay of a held-out take (`training/live_replay.py`, PC local commit), with the live flags from `policies.md`.

## Outputs
- `run.md` -> `output/`: each command, pass/fail, the fault count

## Check
`pass` only when all four checks pass; any failure is `fail: <check>`. Written to `output/check.md` by whoever ran them.

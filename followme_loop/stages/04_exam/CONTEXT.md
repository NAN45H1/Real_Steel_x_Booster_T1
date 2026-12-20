# 04_exam - score checkpoints, pick a candidate

One job: score the best checkpoints of this turn against the current main and name one candidate.

## Inputs
- Working (this run): `../03_train/output/run.md`
- Reference (every run): `../../_shared/rules.md`
- Reference (every run): `../../_shared/policies.md`

Do NOT load: training code, other turns' exam tables.

## Process
1. If `../03_train/output/check.md` is not `pass`, stop.
2. Score each candidate and the main policy, stock arms, same flags: per-movement on Mike's takes (stayed up out of N, walk distance share), held-out `test_*` takes, shove test, LAFAN1 exam2, joint error. Isaac Lab cross-check when it is set up.
3. Rank by balance 3 : accuracy 2, walking right after balance. Write the table to `output/exam.md`.
4. If a candidate wins, add it to `../../_shared/policies.md` as candidate. Don't make it main.

## Outputs
- `exam.md` -> `output/` (the score table)
- `run.md` -> `output/`

## Check
`pass` when the candidate stays up on at least as many takes and held-out takes as the main policy and is not worse on shoves; else `fail: <which score>`. Written to `output/check.md`.

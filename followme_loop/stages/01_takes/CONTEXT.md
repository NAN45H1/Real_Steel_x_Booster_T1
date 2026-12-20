# 01_takes - suit exports to clean takes

One job: turn Mike's Rokoko Studio BVH exports into `.jsonl` takes that the dataset step can read.

## Inputs
- Working (this run): the BVH exports Mike names (Rokoko Studio, Skeleton = HumanIK, 30 fps); their path goes in `output/run.md`
- Reference (every run): `../../_shared/rules.md`
- Reference (every run): `../../_templates/run.md`

Do NOT load: training logs, checkpoints, other stages' outputs.

## Process
1. If Mike hasn't said where the exports are, stop and ask. Export file names often don't match their content: name each take by what it shows.
2. Convert each export: `python training/studio_bvh_to_take.py <file.bvh>` (on branch `claude/project-thread-ll7xkc`), writing to `takes/mike/<name>.jsonl`. `takes/mike` is not gitignored: never `git add -A` there.
3. Rename the held-out takes to `test_*` (pick a walk, a box move and a free take that training never sees).
4. Copy `../../_templates/run.md` to `output/run.md`: takes, minutes, which are held out, any sensor dropouts seen.

## Outputs
- `run.md` -> `output/`

## Check
Mike skims the take list in `output/run.md` (names match content, held-out set chosen) and writes `check.md` with `pass` or `fail: <why>`.

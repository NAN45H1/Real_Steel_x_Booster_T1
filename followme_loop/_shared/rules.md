# Standing rules - Mike's, for every turn of the loop

Each line is Mike's decision, with its date. Change a line only when Mike changes the rule.

## Priorities
- Balance comes first, then walking (covering real distance), then accuracy. Scoring weight balance 3 : accuracy 2 (2026-12-07); walking top priority after balance (2026-12-15).
- Some of Mike's moves are beyond the robot: staying up matters more than matching them (2026-12-14).
- Train and pick checkpoints on stock arms only; custom wrists and hands won't be fitted soon (2026-12-14).
- Body only: hands are a later, separate policy (2026-12-09).

## Motion limits
- Stop at joint limits, never drive into them: live runs use `--soft-limits` (2026-12-14).
- Feet: lift one foot for one-leg stands, never both feet off the ground (2026-12-14).
- Suit feet are forced straight ahead: `--feet-ahead` (2026-12-14).

## Data
- Keep takes with suit sensor dropouts; live teleop has them too. No garbage targets (2026-12-14).
- Takes named `test_*` are held out and never trained on.

## Machines
- Train on mylly (the club RTX 5090) by default; leave room for others (8,192 robots) and check `nvidia-smi` first (2026-12-14). Access and house rules are in the project's private notes, never in this public repo.
- Check training regularly and change what isn't working instead of letting it run unattended (2026-12-14).

## Code and robot
- Never change versions that already work. New things go in as new files and replace the old only after Mike approves on Lindy (2026-12-06).
- No pushes to this public repo's `main` without Mike's OK (2026-12-13).
- Real-robot runs need Mike present. First runs on the gantry, `--seconds 10`, no fast running.
- Mike says when to switch the main policy; a better candidate is reported, not swapped in.

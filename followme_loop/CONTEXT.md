# Follow-me loop - the pipeline

The flow in one line: record Mike, build the motions, train, score, prove it safe, run it on Lindy.

| Stage | Job | Runs on |
|---|---|---|
| [`01_takes`](stages/01_takes/CONTEXT.md) | suit BVH exports to clean takes | laptop / PC |
| [`02_dataset`](stages/02_dataset/CONTEXT.md) | takes to training motions + held-out | PC |
| [`03_train`](stages/03_train/CONTEXT.md) | fine-tune from the best checkpoint | mylly (RTX 5090) by default |
| [`04_exam`](stages/04_exam/CONTEXT.md) | score checkpoints, pick a candidate | PC / mylly |
| [`05_preflight`](stages/05_preflight/CONTEXT.md) | safety, follow check, live replay | PC |
| [`06_robot`](stages/06_robot/CONTEXT.md) | suit in sim, then gantry run | laptop + Lindy, Mike present |

Factory (stable, every run): [`_shared/rules.md`](_shared/rules.md), [`_shared/policies.md`](_shared/policies.md).
Product (new each run): each stage's `output/run.md` (copied from [`_templates/run.md`](_templates/run.md)) and `check.md`. Big files (BVH, npz, checkpoints, videos) stay on the PC or mylly; `run.md` names their paths.

Status is whatever exists: a stage is done when its `output/` holds `run.md` and a `check.md` whose first line is `pass`. A `fail: <why>` stops the loop there.

A new turn of the loop starts by moving the last turn's `output/*.md` into `output/<date>/` in each stage, so the top of every `output/` is the current turn.

Why one deliberate break of invariant 8: some commands below name scripts that are only on the training branch `claude/project-thread-ll7xkc` or local PC commits, not on `main`. They are named in Process, not Inputs, so the link check doesn't demand them; each says where it lives.

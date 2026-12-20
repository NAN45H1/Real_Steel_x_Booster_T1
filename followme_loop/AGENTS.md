# Follow-me training loop - entry file

This workspace runs one turn of Lindy's follow-me loop: Mike's suit takes in, a checked policy on the real robot out. The code lives in [`../training/`](../training/README.md); this folder only says which step comes next, what it reads, what it writes and how it is checked.

## Where things live

| Folder | What it holds |
|---|---|
| `stages/` | the loop, in order: takes, dataset, train, exam, preflight, robot |
| `_shared/` | factory: Mike's standing rules and the current best policies |
| `_templates/` | `run.md`, the note every stage writes to its `output/` |
| `_tools/` | `links.py` checks every link and input path here |

## Route by what just happened

| If | Go to | Then stop at |
|---|---|---|
| Mike recorded or exported new suit takes | [01_takes](stages/01_takes/CONTEXT.md) | its check |
| a stage's `output/check.md` says `pass` | the next numbered stage | its check |
| training stalled or regressed | [03_train](stages/03_train/CONTEXT.md) | its check |
| a new checkpoint to judge | [04_exam](stages/04_exam/CONTEXT.md) | its check |
| asked for status | scan `stages/*/output/` for `run.md` and `check.md` | report what exists |
| need the rules or the current best policy | [rules](_shared/rules.md), [policies](_shared/policies.md) | - |

## The one rule

Nothing moves to the next stage until the last one's `check.md` says `pass`. Stage 06 always needs Mike present.

The loop in one screen: [CONTEXT.md](CONTEXT.md).

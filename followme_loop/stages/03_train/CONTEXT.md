# 03_train - fine-tune from the best checkpoint

One job: fine-tune the follow-me policy on this turn's dataset until it stops improving.

## Inputs
- Working (this run): `../02_dataset/output/run.md`
- Reference (every run): `../../_shared/rules.md`
- Reference (every run): `../../_shared/policies.md`

Do NOT load: exam tables from earlier turns, preflight or robot notes.

## Process
1. If `../02_dataset/output/check.md` is not `pass`, stop.
2. On mylly: `nvidia-smi` first; if another big job runs, use 8,192 robots or wait. Work only in our own folder, in our own tmux.
3. Start from the full checkpoint (with optimizer) of the policy in `policies.md`, not an exported `policy.pt` (that fine-tune regressed). Command shape: `training/lindy_stock.py stock_walk lindy_gpu_train.py train lafan1_mike_walk --resume --focus mike,mike_oneleg:20,mike_walk:10 --envs 8192` (branch `claude/project-thread-ll7xkc` plus PC local commits).
4. Keep the auto-scoring loop running beside training (every 1,000 iterations). Check about hourly: if two checks in a row are flat or worse, change one thing (reward, practice share, learning rate), note it in `run.md`, resume from the latest checkpoint.

## Outputs
- `run.md` -> `output/`: command, start and end iteration, every change and why, checkpoint folder path

## Check
The scoring log shows a checkpoint that beats the start on walk distance or stayed-up without losing the other, or training is stopped with `fail: plateau at <it>`. Written to `output/check.md`.

"""Exams for the stock-arm follow-me policy (lindy_stock.py): the general policy's exams, once per arm setup.

    python training/lindy_stock_eval.py check training/policies/general            # one policy, every arm setup
    python training/lindy_stock_eval.py watch stock                                # each new checkpoint of a run

Per arm setup (lindy_stock.ARMS; default stock and left) it runs what eval_general does on the general policy:
  - live:  lindy_follow.py live on the 6 suit takes alone and chained (out of 7), through live_safety;
  - hard:  the same with --hard (suit lag and jitter, shoves, forearm/hand weight off);
  - exam:  lindy_follow.py exam2 --level 2 on the 23 held-out pieces alone and chained (out of 24);
  - held-out: lindy_follow.py motion on each held-out piece: stayed up, and PASS (also close).
Score per setup is Mike's 3 : 2 balance : accuracy (2026-12-07, mylly's eval_general.sh at level 2):
    1200 * mean((live + hard) / 14, exam / 24, up / 23) + 800 * pass / 23      (max 2000)
and a checkpoint's score is the WORST of its setups, so the kept policy is the one that is safe on every arm the robot
may have. `watch` keeps the best at training/policies/<run> (policy.pt, info.json, heldout.txt, follow_check.json).
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAINING = REPO / "training"
MOTIONS = TRAINING / "motions"
POLICIES = TRAINING / "policies"
RUNS = TRAINING / "logs" / "mjw"
SIM_PY = REPO / "external" / "sim-venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
STOCK = TRAINING / "lindy_stock.py"
SETUPS = ("stock", "left")


def follow(arms, *args, timeout=3600):
    """lindy_follow.py with lindy_stock's ARMS model -> its output."""
    p = subprocess.run([str(SIM_PY), str(STOCK), arms, "lindy_follow.py", *map(str, args)], capture_output=True,
                       text=True, timeout=timeout, cwd=str(REPO))
    return p.stdout + p.stderr


def exam(policy, arms, workers):
    """Every exam on one policy with one arm setup -> dict of results and log lines."""
    takes = sorted((MOTIONS / "takes").glob("*.jsonl"))
    held = sorted((MOTIONS / "lafan1_heldout").glob("*.npz"))
    with cf.ThreadPoolExecutor(workers) as pool:
        f_live = pool.submit(follow, arms, "live", policy, *takes)
        f_hard = pool.submit(follow, arms, "live", policy, *takes, "--hard")
        f_exam = pool.submit(follow, arms, "exam2", policy, *held, "--level", "2")
        f_motion = [(h.stem, pool.submit(follow, arms, "motion", policy, h)) for h in held]
        live_out, hard_out, exam_out = f_live.result(), f_hard.result(), f_exam.result()
        motion_out = [(n, f.result()) for n, f in f_motion]

    def num(rx, text, default=0):
        m = re.search(rx, text)
        return int(m.group(1)) if m else default

    r = {"live": num(r"Live exam: (\d+) of", live_out), "hard": num(r"Hard live exam: (\d+) of", hard_out),
         "exam": num(r"Exam level \d+: (\d+) of", exam_out), "exam_n": num(r"Exam level \d+: \d+ of (\d+)", exam_out, 24),
         "n": len(motion_out), "up": sum("fell at" not in o for _, o in motion_out),
         "pass": sum("Result : PASS" in o for _, o in motion_out)}
    r["score"] = round(1200 * ((r["live"] + r["hard"]) / 14 + r["exam"] / max(1, r["exam_n"]) + r["up"] / max(1, r["n"])) / 3
                       + 800 * r["pass"] / max(1, r["n"]), 1)
    lines = ["   %s live %s" % (arms, l.strip()) for l in live_out.splitlines() if re.search("PASS|FAIL", l)]
    lines += ["   %s hard %s" % (arms, l.strip()) for l in hard_out.splitlines() if re.search("PASS|FAIL", l)]
    lines += ["   %s exam2 %s" % (arms, l.strip()) for l in exam_out.splitlines()
              if re.search("PASS|FAIL", l) and not l.startswith("Exam")]
    for name, o in motion_out:
        res = " | ".join(l.strip() for l in o.splitlines() if re.match(r"^(Result|Joints)", l))
        lines.append("   %s held-out %s: %s" % (arms, name, res or o.strip().splitlines()[-1:]))
    if not (r["live"] or r["hard"] or r["exam"] or r["up"]):   # nothing at all: probably a crash, show it
        lines.append("   %s OUTPUT: %s" % (arms, (live_out + exam_out)[-1500:]))
    return r, lines


def summary(arms, r):
    return ("%s: live %d of 7, hard %d of 7, exam level 2 %d of %d, up %d of %d, PASS %d of %d, score %.0f"
            % (arms, r["live"], r["hard"], r["exam"], r["exam_n"], r["up"], r["n"], r["pass"], r["n"], r["score"]))


def check(policy, setups, workers, log=None):
    results, lines = {}, []
    for arms in setups:
        r, ls = exam(policy, arms, workers)
        results[arms] = r
        lines += ls
    score = min(r["score"] for r in results.values())
    head = "; ".join(summary(a, r) for a, r in results.items()) + "; worst %.0f" % score
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(head + "\n" + "\n".join(lines) + "\n")
    return score, head, lines, results


def export(ckpt, dest):
    """policy.pt + info.json from one checkpoint (lindy_gpu_train's export, for a given checkpoint)."""
    sys.path[:0] = [str(REPO / "external" / "booster_deploy"), str(TRAINING)]
    import torch
    import lindy_gpu_train as G
    from mj_env import OBS_SIZE
    s = torch.load(ckpt, map_location="cpu")
    ac = G.build(torch)(OBS_SIZE, 23)
    ac.load_state_dict(s["model"])
    dest.mkdir(parents=True, exist_ok=True)
    G.torchscript_actor(torch, ac.eval(), OBS_SIZE).save(str(dest / "policy.pt"))
    info = {"motion": "lafan1", "arms": "stock-arm fine-tune (lindy_stock.py ARMS train: 0-1.3 kg at each wrist)",
            "trained_in": "MuJoCo Warp on the GPU (mjw_env.py, lindy_gpu_train.py PPO) via lindy_stock.py",
            "env_steps": int(s["env_steps"]), "iteration": int(s["iteration"]),
            "checkpoint": str(Path(ckpt).resolve().relative_to(REPO.resolve())).replace("\\", "/"),
            "exported": datetime.datetime.now().isoformat(timespec="seconds")}
    (dest / "info.json").write_text(json.dumps(info, indent=2) + "\n")


def watch(run, setups, workers, best, every):
    import shutil
    folder, log = RUNS / run, RUNS / ("%s_eval.log" % run)
    keep, cand = POLICIES / run, POLICIES / (run + "_candidate")
    state = RUNS / ("%s_eval_state.json" % run)
    st = json.loads(state.read_text()) if state.exists() else {"checked": 0, "best": best}
    print("Watching %s (best %.0f, checked up to %d)" % (folder, st["best"], st["checked"]), flush=True)
    while True:
        its = sorted(int(p.stem.split("_")[1]) for p in folder.glob("model_*.pt"))
        new = [i for i in its if i > st["checked"] and (i - its[0]) % every == 0]
        if not new:
            time.sleep(60)
            continue
        it = new[-1]   # the newest: skip ones that piled up while the last exam ran
        st["checked"] = it
        export(folder / ("model_%d.pt" % it), cand)
        t0 = time.time()
        score, head, lines, _ = check(cand, setups, workers)
        with open(log, "a", encoding="utf-8") as f:
            f.write("%s  iteration %d (%.0f min): %s\n%s\n" % (datetime.datetime.now().isoformat(timespec="seconds"),
                                                              it, (time.time() - t0) / 60, head, "\n".join(lines)))
        if score >= st["best"]:
            st["best"] = score
            keep.mkdir(parents=True, exist_ok=True)
            for n in ("policy.pt", "info.json"):
                shutil.copyfile(cand / n, keep / n)
            follow("stock", "take", keep, MOTIONS / "takes" / "run2_subject4.jsonl")   # follow_check.json for lindy_live
            (keep / "heldout.txt").write_text("iteration %d: %s\n%s\n" % (it, head, "\n".join(lines)), encoding="utf-8")
            with open(log, "a", encoding="utf-8") as f:
                f.write("   NEW BEST %.0f -> %s\n" % (score, keep))
        state.write_text(json.dumps(st))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("policy")
    c.add_argument("--setups", default=",".join(SETUPS))
    c.add_argument("--workers", type=int, default=4)
    w = sub.add_parser("watch")
    w.add_argument("run")
    w.add_argument("--setups", default=",".join(SETUPS))
    w.add_argument("--workers", type=int, default=4)
    w.add_argument("--best", type=float, default=0.0, help="score to beat (e.g. the starting policy's worst-setup score)")
    w.add_argument("--every", type=int, default=250, help="only checkpoints this many iterations apart")
    a = ap.parse_args(argv)
    setups = tuple(s for s in a.setups.split(",") if s)
    if a.cmd == "check":
        score, head, lines, results = check(a.policy, setups, a.workers)
        print("\n".join(lines))
        print(head)
        return 0
    watch(a.run, setups, a.workers, a.best, a.every)
    return 0


if __name__ == "__main__":
    sys.exit(main())

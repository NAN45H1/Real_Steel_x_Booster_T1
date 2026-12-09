"""Lower-noise exams for the stock-arm policy: lindy_stock_eval's exams, with the random ones (live --hard, exam2)
repeated over several fixed seeds (the same seeds for every checkpoint), plus exam level 3 reported alongside.

    python training/lindy_stock_eval2.py check training/policies/general --seeds 0,1,2,3
    python training/lindy_stock_eval2.py watch stockb --best 1788

Score per setup, as lindy_stock_eval (Mike's 3 : 2), with hard and exam2 averaged over the seeds:
    1200 * mean((live + mean hard) / 14, mean exam2 / 24, up / 23) + 800 * pass / 23
A checkpoint's score is its worst setup. live and the held-out runs have no randomness, so they run once.
Level 3 (more lag, jitter, 120 N shoves every 2.5-5 s, slipperier) is shown as L3, not in the score, so scores
stay comparable with lindy_stock_eval's.
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lindy_stock_eval as E  # noqa: E402

SEEDED = E.TRAINING / "lindy_follow_seeded.py"


def follow(arms, seed, *args):
    env = dict(os.environ, LINDY_SEED=str(seed))
    p = subprocess.run([str(E.SIM_PY), str(E.STOCK), arms, str(SEEDED), *map(str, args)], capture_output=True,
                       text=True, timeout=3600, cwd=str(E.REPO), env=env)
    return p.stdout + p.stderr


def num(rx, text):
    m = re.search(rx, text)
    return int(m.group(1)) if m else 0


def check(policy, setups, seeds, workers):
    """Every exam on every setup in one pool -> (worst score, summary line, per-setup results)."""
    takes = sorted((E.MOTIONS / "takes").glob("*.jsonl"))
    held = sorted((E.MOTIONS / "lafan1_heldout").glob("*.npz"))
    with cf.ThreadPoolExecutor(workers) as pool:
        jobs = {}
        for a in setups:
            jobs[a, "live"] = [pool.submit(follow, a, 0, "live", policy, *takes)]
            jobs[a, "hard"] = [pool.submit(follow, a, s, "live", policy, *takes, "--hard") for s in seeds]
            jobs[a, "exam"] = [pool.submit(follow, a, s, "exam2", policy, *held, "--level", "2") for s in seeds]
            jobs[a, "l3"] = [pool.submit(follow, a, s, "exam2", policy, *held, "--level", "3") for s in seeds]
            jobs[a, "motion"] = [pool.submit(follow, a, 0, "motion", policy, h) for h in held]
        out = {k: [f.result() for f in v] for k, v in jobs.items()}
    results = {}
    for a in setups:
        mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
        r = {"live": num(r"Live exam: (\d+) of", out[a, "live"][0]),
             "hard": mean([num(r"Hard live exam: (\d+) of", o) for o in out[a, "hard"]]),
             "exam": mean([num(r"Exam level 2: (\d+) of", o) for o in out[a, "exam"]]),
             "l3": mean([num(r"Exam level 3: (\d+) of", o) for o in out[a, "l3"]]),
             "n": len(held), "up": sum("fell at" not in o for o in out[a, "motion"]),
             "pass": sum("Result : PASS" in o for o in out[a, "motion"])}
        if not (r["live"] or r["hard"] or r["exam"] or r["up"]):   # nothing at all: probably a crash
            raise RuntimeError("exam produced nothing for %s:\n%s" % (a, (out[a, "live"][0] + out[a, "exam"][0])[-1500:]))
        r["score"] = round(1200 * ((r["live"] + r["hard"]) / 14 + r["exam"] / 24 + r["up"] / r["n"]) / 3
                           + 800 * r["pass"] / r["n"], 1)
        results[a] = r
    worst = min(r["score"] for r in results.values())
    head = "; ".join("%s: live %d, hard %.2f, exam %.2f, L3 %.2f, up %d, pass %d, score %.0f"
                     % (a, r["live"], r["hard"], r["exam"], r["l3"], r["up"], r["pass"], r["score"])
                     for a, r in results.items()) + "; worst %.0f" % worst
    return worst, head, results


def watch(run, setups, seeds, workers, best, every):
    folder, log = E.RUNS / run, E.RUNS / ("%s_eval2.log" % run)
    keep, cand = E.POLICIES / run, E.POLICIES / (run + "_candidate")
    state = E.RUNS / ("%s_eval2_state.json" % run)
    st = json.loads(state.read_text()) if state.exists() else {"checked": 0, "best": best}
    print("Watching %s (best %.0f, checked up to %d, seeds %s)" % (folder, st["best"], st["checked"], seeds), flush=True)
    while True:
        its = sorted(int(p.stem.split("_")[1]) for p in folder.glob("model_*.pt"))
        new = [i for i in its if i > st["checked"] and i % every == 0]
        if not new:
            time.sleep(60)
            continue
        it = new[-1]   # the newest: skip ones that piled up while the last exam ran
        st["checked"] = it
        E.export(folder / ("model_%d.pt" % it), cand)
        t0 = time.time()
        score, head, _ = check(cand, setups, seeds, workers)
        with open(log, "a", encoding="utf-8") as f:
            f.write("%s  iteration %d (%.0f min): %s\n" % (datetime.datetime.now().isoformat(timespec="seconds"),
                                                         it, (time.time() - t0) / 60, head))
        if score > st["best"]:
            st["best"] = score
            keep.mkdir(parents=True, exist_ok=True)
            for n in ("policy.pt", "info.json"):
                shutil.copyfile(cand / n, keep / n)
            E.follow("stock", "take", keep, E.MOTIONS / "takes" / "run2_subject4.jsonl")   # follow_check.json
            (keep / "heldout.txt").write_text("iteration %d: %s\n" % (it, head), encoding="utf-8")
            with open(log, "a", encoding="utf-8") as f:
                f.write("   NEW BEST %.0f -> %s\n" % (score, keep))
        state.write_text(json.dumps(st))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "watch"):
        p = sub.add_parser(name)
        p.add_argument("policy" if name == "check" else "run")
        p.add_argument("--setups", default="stock,left,both")
        p.add_argument("--seeds", default="0,1,2,3")
        p.add_argument("--workers", type=int, default=24)
        if name == "watch":
            p.add_argument("--best", type=float, required=True, help="worst-setup score to beat (it133750's)")
            p.add_argument("--every", type=int, default=250)
    a = ap.parse_args(argv)
    setups = tuple(a.setups.split(","))
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.cmd == "check":
        print(check(a.policy, setups, seeds, a.workers)[1])
        return 0
    watch(a.run, setups, seeds, a.workers, a.best, a.every)
    return 0


if __name__ == "__main__":
    sys.exit(main())

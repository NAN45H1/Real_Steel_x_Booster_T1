"""lindy_live.py with less lag: same flow, same safety, same flags, less compute lag (measured with live_latency.py).

    python training/lindy_live_fast.py training/policies/general --sim             # rehearsal in MuJoCo
    python3 training/lindy_live_fast.py training/policies/general --seconds 10     # on Lindy, as lindy_live.py

  1. --lead SECONDS (experimental, off by default): the shoulders' and elbows' targets are predicted that far
     ahead (live_predict.py). It cuts arm lag, but with the current policy Lindy fell more often in the hard
     live exam, so leave it off on the robot until a policy is trained for it.
  2. Torch runs the policy on one thread: a small network gains nothing from more, and thread hand-offs made
     rare 10-50 ms stalls in a 20 ms step.
  3. The retargeting IK stops after IK_ITERATIONS instead of 30: the same pose within 0.002 rad on the test
     takes, and no more 7 ms frames when the IK can't settle.

lindy_live.py itself is unchanged; this file only swaps those parts in before running it.
"""
import argparse
import subprocess
import sys
from pathlib import Path

LEAD_SECONDS = 0.0   # off: in MuJoCo every look-ahead tried cut arm lag but lost balance more often (hard exam)
IK_ITERATIONS = 12


def install(lead):
    """Swap the three changes into live_suit and torch, for lindy_live.py to pick up. Returns an undo function."""
    import torch
    import live_predict
    import live_suit

    class FastRetargeter(live_suit.LiveRetargeter):
        def __call__(self, bones):
            q = self.robot.solve(live_suit.rt.human_targets(self._axes(bones), self.scale), 1,
                                 iterations=IK_ITERATIONS).copy()
            q[2] -= self.floor
            return q

    saved = (torch.get_num_threads(), live_suit.LiveRetargeter, live_suit.LiveTarget)
    torch.set_num_threads(1)
    live_suit.LiveRetargeter = FastRetargeter
    if lead > 0:
        live_suit.LiveTarget = live_predict.lead_target(lead)

    def undo():
        torch.set_num_threads(saved[0])
        live_suit.LiveRetargeter, live_suit.LiveTarget = saved[1], saved[2]
    return undo


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--lead", type=float, default=LEAD_SECONDS)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("-h", "--help", action="store_true")
    ours, rest = ap.parse_known_args(raw)
    if ours.help:
        print(__doc__)
        print("--lead SECONDS   arm look-ahead (default %.2f; 0 = off). Every other flag is lindy_live.py's:\n"
              % LEAD_SECONDS)
        import lindy_live
        return lindy_live.main(["--help"])
    if not 0 <= ours.lead <= 0.1:
        ap.error("--lead must be between 0 and 0.1 s")

    import lindy_deploy as deploy
    import lindy_sim2sim as sim
    venv = sim.SIM_VENV if ours.sim else deploy.ROBOT_VENV
    if Path(sys.prefix).resolve() != venv.resolve():
        py = sim.venv_python(venv)
        if not (py.exists() and sim.DEPLOY.exists()):
            print("Set up first:  python training/setup_env.py %s" % ("sim" if ours.sim else "robot"))
            return 1
        return subprocess.call([str(py), str(Path(__file__).resolve()), *raw])

    import lindy_live
    install(ours.lead)
    print("Low-lag run: arm look-ahead %.0f ms, 1 torch thread, IK %d iterations" % (1000 * ours.lead, IK_ITERATIONS))
    return lindy_live.main(rest + (["--sim"] if ours.sim else []))


if __name__ == "__main__":
    sys.exit(main())

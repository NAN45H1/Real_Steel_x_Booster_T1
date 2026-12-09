"""lindy_follow.py with its exam seeds shifted by LINDY_SEED (default 0 = exactly lindy_follow), so an exam can be
repeated with other (but fixed) pushes, lag, jitter and masses:

    LINDY_SEED=3 python training/lindy_follow_seeded.py exam2 POLICY held/*.npz --level 2
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lindy_follow  # noqa: E402

OFFSET = 1000003 * int(os.environ.get("LINDY_SEED", "0"))   # far from lindy_follow's own seeds 0.. and 1000..
_follow_safe = lindy_follow.follow_safe


def follow_safe(policy, frames, torque_fraction, fault=None, watch=False, **filter_kw):
    if fault is not None and fault[0] == "hard":
        fault = ("hard", fault[1] + OFFSET)
    return _follow_safe(policy, frames, torque_fraction, fault, watch, **filter_kw)


lindy_follow.follow_safe = follow_safe   # live_check and exam2 look it up in lindy_follow's globals

if __name__ == "__main__":
    sys.exit(lindy_follow.main())

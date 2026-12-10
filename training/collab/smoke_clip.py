"""A 4 s test clip with no real motion: robots A and B stand in booster_train's default pose 0.9 m apart, facing
each other, with a box on the floor between them. Only for collab_train.py smoke (does the env build and step?),
never for training.

    python training/collab/smoke_clip.py training/motions/collab/smoke_inputs
    python training/collab/collab_motion.py .../a.csv .../b.csv .../box.csv --fps 50 --box-size 0.4 0.3 0.3 --out training/motions/collab/smoke
"""
import math
import sys
from pathlib import Path

import numpy as np

# booster_train BOOSTER_T1_CFG init_state, in Booster's CSV joint order (training/README.md section 3)
STAND = [0.0, 0.0,                    # head yaw, pitch
         0.2, -1.3, 0.0, -0.5,        # left shoulder pitch, roll, elbow pitch, yaw
         0.2, 1.3, 0.0, 0.5,          # right
         0.0,                         # waist yaw
         -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,   # left hip pitch, roll, yaw, knee, ankle pitch, roll
         -0.2, 0.0, 0.0, 0.4, -0.2, 0.0]   # right
TRUNK_Z = 0.68
FRAMES = 200   # 4 s at 50 fps


def robot_rows(x: float, yaw: float) -> np.ndarray:
    quat_xyzw = [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]
    return np.tile([x, 0.0, TRUNK_Z, *quat_xyzw, *STAND], (FRAMES, 1))


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "a.csv", robot_rows(-0.45, 0.0), delimiter=",")       # faces +x
    np.savetxt(out / "b.csv", robot_rows(0.45, math.pi), delimiter=",")    # faces -x
    np.savetxt(out / "box.csv", np.tile([0.0, 0.0, 0.15, 0.0, 0.0, 0.0, 1.0], (FRAMES, 1)), delimiter=",")
    print("wrote a.csv, b.csv, box.csv to %s" % out)


if __name__ == "__main__":
    main()

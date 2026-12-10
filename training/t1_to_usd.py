"""Convert the checked T1 URDF (t1_model.py fix) to USD for Isaac Lab, with exactly the import settings booster_train
uses for the T1 (its BOOSTER_T1_CFG spawn: floating base, self collisions, drives with zero gains because the
actuator model sets them), then read the USD back and check that every link mass and joint range survived.

    python training/t1_model.py fix
    external/gpu-venv/bin/python training/t1_to_usd.py          # Windows: external\\gpu-venv\\Scripts\\python.exe
    -> external/booster_assets/robots/T1/usd/T1_23dof_checked.usd

Needs the NVIDIA PC (setup_env.py gpu: Isaac Sim 5.1, Isaac Lab 2.3.2, booster_train).
"""
import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t1_model  # noqa: E402
from booster_train.assets.robots.booster_t1 import BOOSTER_T1_CFG  # noqa: E402
from isaaclab.sim.converters import UrdfConverter  # noqa: E402
from pxr import Usd, UsdPhysics  # noqa: E402

USD_DIR = t1_model.T1_DIR / "usd"
USD_NAME = "T1_23dof_checked.usd"
MASS_TOL = 1e-4   # kg
ANGLE_TOL = 0.05  # deg


def convert() -> Path:
    if not t1_model.CHECKED_URDF.exists():
        raise FileNotFoundError("%s is missing: run `python training/t1_model.py fix` first" % t1_model.CHECKED_URDF)
    cfg = BOOSTER_T1_CFG.spawn.replace(asset_path=str(t1_model.CHECKED_URDF), usd_dir=str(USD_DIR),
                                       usd_file_name=USD_NAME, force_usd_conversion=True)
    return Path(UrdfConverter(cfg).usd_path)


def compare(usd_path: Path) -> list[str]:
    """Link masses and joint ranges in the USD that differ from the checked URDF."""
    urdf = ET.parse(t1_model.CHECKED_URDF).getroot()
    masses, limits = t1_model.urdf_masses(urdf), t1_model.urdf_limits(urdf)
    stage = Usd.Stage.Open(str(usd_path))
    usd_masses, usd_limits = {}, {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.MassAPI) and prim.GetName() in masses:
            usd_masses[prim.GetName()] = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
        if prim.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(prim)
            usd_limits[prim.GetName()] = (j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get())   # degrees
    problems = []
    for name, kg in masses.items():
        if name not in usd_masses:
            problems.append("link %s has no mass in the USD" % name)
        elif abs(usd_masses[name] - kg) > MASS_TOL:
            problems.append("mass %s: URDF %.4f, USD %.4f kg" % (name, kg, usd_masses[name]))
    for name, (lo, hi) in limits.items():
        if name not in usd_limits:
            problems.append("joint %s is not in the USD" % name)
        elif any(abs(math.degrees(a) - b) > ANGLE_TOL for a, b in zip((lo, hi), usd_limits[name])):
            problems.append("range %s: URDF (%.2f, %.2f), USD (%.2f, %.2f) deg"
                            % (name, math.degrees(lo), math.degrees(hi), *usd_limits[name]))
    return problems


def main() -> None:
    usd_path = convert()
    problems = compare(usd_path)
    print("wrote %s" % usd_path)
    print("\n".join(problems) if problems else "USD matches the checked URDF: every link mass and joint range")
    app.close()
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()

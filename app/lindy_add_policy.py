"""Add a trained policy to the app in one step: copy it in, check it, send it to Lindy.

    python app/lindy_add_policy.py D:/somewhere/my_policy                      # a motion (has motion.npz)
    python app/lindy_add_policy.py D:/somewhere/general_new --take held_out.jsonl   # a follow-me policy
    python app/lindy_add_policy.py <folder> --name boxing2 --to 172.20.10.3       # also copy it to Lindy

Or press "Add policy..." in the launcher, which does the same.

1. Copy: the folder goes to training/policies/<name>, where the app lists it.
2. Check, with the same programs as by hand (each refuses to run a policy whose check didn't pass):
   - motion (the folder has motion.npz): `lindy_sim2sim.py check` -> check.json
   - follow-me (no motion.npz): with --take, `lindy_safety_check.py`, then `lindy_follow.py take` ->
     follow_check.json. Without --take a follow_check.json that came with the folder is kept (it is tied
     to policy.pt by its hash, so a stale one is refused on the robot anyway).
3. Lindy (with --to): the folder goes to ~/lindy/training/policies/<name> over SSH, check files included.
   The launcher's "Copy new version" only sends code from git, and policy weights are never in git.
"""
import argparse
import getpass
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TRAINING = REPO / "training"
POLICIES = TRAINING / "policies"
WEIGHTS = ("policy.pt", "policy.onnx")
LINDY_POLICIES = "lindy/training/policies"  # under the login's home on Lindy
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # from the launcher: no console window pops up


def kind(folder: Path) -> str:
    """'motion' plays one recorded motion (motion.npz is in the folder); 'follow' follows the suit."""
    if not any((folder / w).is_file() for w in WEIGHTS):
        raise ValueError("%s has no policy.pt or policy.onnx: not a policy folder" % folder)
    return "motion" if (folder / "motion.npz").is_file() else "follow"


def copy_in(src: Path, name: str, replace: bool, root: Path | None = None) -> Path:
    """Copy the policy folder to training/policies/<name> (or root/<name>) and return the new folder."""
    root = POLICIES if root is None else root
    src = src.resolve()
    kind(src)
    dest = (root / name).resolve()
    if dest == src:
        return dest  # already in place
    if dest.exists():
        if not replace:
            raise ValueError("training/policies/%s already exists: pick another name or use --replace" % name)
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    return dest


def _run(argv, say) -> int:
    """Run a training program, its output line by line to say(); its exit code."""
    say("$ " + " ".join(str(a) for a in argv))
    proc = subprocess.Popen([str(a) for a in argv], cwd=str(REPO), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace", creationflags=NO_WINDOW)
    for line in proc.stdout:
        say(line.rstrip("\n"))
    return proc.wait()


def check(folder: Path, take: Path | None, say) -> bool:
    """Run the policy's checks; True if it may run on Lindy."""
    py = sys.executable  # each program moves itself into the sim venv
    if kind(folder) == "motion":
        say("Checking the motion in MuJoCo...")
        return _run([py, TRAINING / "lindy_sim2sim.py", "check", folder], say) == 0
    if take is None:
        ok = (folder / "follow_check.json").is_file()
        say("Follow-me policy, no test take given: %s." % (
            "keeping the follow_check.json it came with" if ok else
            "NOT checked, so the app won't offer it for Follow me (add it again with a take it never trained on)"))
        return ok
    (folder / "follow_check.json").unlink(missing_ok=True)  # only this run's verdict counts
    say("Safety check: the live safety filter with faults on purpose...")
    if _run([py, TRAINING / "lindy_safety_check.py", folder, take], say) != 0:
        return False
    say("Follow check: the take played as if live...")
    return _run([py, TRAINING / "lindy_follow.py", "take", folder, take], say) == 0


def upload(folder: Path, host: str, user: str, password: str, say) -> None:
    """Copy the folder to ~/lindy/training/policies/<name> on Lindy (replacing one of that name)."""
    import paramiko
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(host, username=user, password=password, timeout=8, allow_agent=False, look_for_keys=False)
    try:
        dest = "%s/%s" % (LINDY_POLICIES, folder.name)
        _, out, _ = client.exec_command("rm -rf ~/%s && mkdir -p ~/%s" % (dest, dest), timeout=30)
        if out.channel.recv_exit_status() != 0:
            raise RuntimeError("couldn't make ~/%s on Lindy" % dest)
        sftp = client.open_sftp()
        try:
            for f in sorted(folder.rglob("*")):
                rel = f.relative_to(folder).as_posix()
                if f.is_dir():
                    sftp.mkdir("%s/%s" % (dest, rel))
                else:
                    sftp.put(str(f), "%s/%s" % (dest, rel))
        finally:
            sftp.close()
    finally:
        client.close()
    say("On Lindy: ~/%s" % dest)


def add(src: Path, name: str | None, take: Path | None, replace: bool, say,
        lindy: tuple[str, str, str] | None = None) -> bool:
    """The whole thing. lindy = (address, login, password) to send it to Lindy too. True if it passed."""
    folder = copy_in(Path(src), name or Path(src).resolve().name, replace)
    say("Added %s policy: %s" % (kind(folder), folder))
    passed = check(folder, take, say)
    say("PASSED: the app offers it." if passed else "NOT PASSED: the app lists it, but won't run it.")
    if lindy is not None:
        say("Sending it to Lindy at %s..." % lindy[0])
        upload(folder, *lindy, say)
    say("Reload the app page to see it.")
    return passed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="the policy folder (policy.pt or policy.onnx in it)")
    ap.add_argument("--name", help="name in the app (default: the folder's name)")
    ap.add_argument("--take", type=Path, help="follow-me: a suit take (.jsonl) the policy never trained on")
    ap.add_argument("--replace", action="store_true", help="replace a policy of the same name")
    ap.add_argument("--to", metavar="ADDRESS", help="also copy it to Lindy at this address (SSH)")
    ap.add_argument("--user", default="booster", help="Lindy's login (default booster)")
    args = ap.parse_args(argv)
    lindy = None
    if args.to:
        lindy = (args.to, args.user, getpass.getpass("Lindy's password: "))
    try:
        return 0 if add(args.folder, args.name, args.take, args.replace, print, lindy) else 1
    except ValueError as e:
        print("Error: %s" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())

"""Tests for lindy_add_policy.py (the launcher's "Add policy..."). No simulator or robot needed.

    python -m unittest app/test_add_policy.py
"""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lindy_add_policy as ap  # noqa: E402
import runs  # noqa: E402


def make_policy(folder, motion=False, follow_check=None):
    folder.mkdir(parents=True)
    (folder / "policy.pt").write_bytes(b"weights")
    (folder / "info.json").write_text("{}")
    if motion:
        (folder / "motion.npz").write_bytes(b"motion")
    if follow_check is not None:
        (folder / "follow_check.json").write_text(json.dumps({"passed": follow_check}))
    return folder


class FakeSsh:
    """paramiko.SSHClient: records commands and the files sent."""
    made = []

    def __init__(self):
        self.commands, self.files, self.dirs = [], {}, []
        FakeSsh.made.append(self)

    def set_missing_host_key_policy(self, _):
        pass

    def connect(self, host, **kw):
        self.host, self.login = host, kw

    def exec_command(self, command, timeout=None):
        self.commands.append(command)
        out = types.SimpleNamespace(channel=types.SimpleNamespace(recv_exit_status=lambda: 0))
        return None, out, None

    def open_sftp(self):
        ssh = self
        return types.SimpleNamespace(put=lambda src, dst: ssh.files.__setitem__(dst, Path(src).read_bytes()),
                                     mkdir=ssh.dirs.append, close=lambda: None)

    def close(self):
        pass


class AddPolicyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "policies"
        self.root.mkdir()
        self.lines = []
        patch = mock.patch.object(ap, "POLICIES", self.root)
        patch.start()
        self.addCleanup(patch.stop)

    def test_kind(self):
        self.assertEqual(ap.kind(make_policy(self.tmp / "dance", motion=True)), "motion")
        self.assertEqual(ap.kind(make_policy(self.tmp / "general")), "follow")
        (self.tmp / "empty").mkdir()
        with self.assertRaisesRegex(ValueError, "not a policy folder"):
            ap.kind(self.tmp / "empty")

    def test_copy_in_and_listed_by_the_app(self):
        src = make_policy(self.tmp / "src" / "walk_321000", follow_check=True)
        dest = ap.copy_in(src, "walk", replace=False, root=self.root)
        self.assertEqual((dest / "policy.pt").read_bytes(), b"weights")
        listed = runs.list_policies(self.root)
        self.assertEqual([(p["name"], p["kind"], p["live_check"]) for p in listed], [("walk", "follow", True)])
        with self.assertRaisesRegex(ValueError, "already exists"):
            ap.copy_in(src, "walk", replace=False, root=self.root)
        (src / "policy.pt").write_bytes(b"newer")
        ap.copy_in(src, "walk", replace=True, root=self.root)
        self.assertEqual((dest / "policy.pt").read_bytes(), b"newer")

    def test_already_in_place_is_left_alone(self):
        folder = make_policy(self.root / "boxing", motion=True)
        self.assertEqual(ap.copy_in(folder, "boxing", replace=False, root=self.root), folder.resolve())

    def test_motion_runs_the_motion_check(self):
        folder = make_policy(self.tmp / "dance", motion=True)
        with mock.patch.object(ap, "_run", return_value=0) as run:
            self.assertTrue(ap.check(folder, None, self.lines.append))
        self.assertIn("lindy_sim2sim.py", str(run.call_args[0][0][1]))

    def test_follow_with_take_runs_safety_then_follow(self):
        folder = make_policy(self.tmp / "general", follow_check=True)
        calls = []

        def run(argv, say):
            calls.append(Path(argv[1]).name)
            self.assertFalse((folder / "follow_check.json").exists())  # the old verdict never counts
            return 0
        with mock.patch.object(ap, "_run", side_effect=run):
            self.assertTrue(ap.check(folder, Path("take.jsonl"), self.lines.append))
        self.assertEqual(calls, ["lindy_safety_check.py", "lindy_follow.py"])

    def test_failed_safety_check_stops_there(self):
        folder = make_policy(self.tmp / "general")
        with mock.patch.object(ap, "_run", return_value=1) as run:
            self.assertFalse(ap.check(folder, Path("take.jsonl"), self.lines.append))
        self.assertEqual(run.call_count, 1)

    def test_follow_without_take_keeps_its_own_check(self):
        self.assertTrue(ap.check(make_policy(self.tmp / "a", follow_check=True), None, self.lines.append))
        self.assertFalse(ap.check(make_policy(self.tmp / "b"), None, self.lines.append))

    def test_add_sends_it_to_lindy(self):
        src = make_policy(self.tmp / "src" / "general", follow_check=True)
        FakeSsh.made.clear()
        with mock.patch.dict(sys.modules, {"paramiko": types.SimpleNamespace(SSHClient=FakeSsh, AutoAddPolicy=object)}):
            self.assertTrue(ap.add(src, None, None, False, self.lines.append, ("172.20.10.3", "booster", "pw")))
        ssh = FakeSsh.made[0]
        self.assertEqual(ssh.host, "172.20.10.3")
        self.assertIn("rm -rf ~/lindy/training/policies/general", ssh.commands[0])
        self.assertEqual(sorted(ssh.files), ["lindy/training/policies/general/follow_check.json",
                                             "lindy/training/policies/general/info.json",
                                             "lindy/training/policies/general/policy.pt"])


if __name__ == "__main__":
    unittest.main()

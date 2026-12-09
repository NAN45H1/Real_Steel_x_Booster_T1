"""python ti5_wrist/test_ti5_wrist.py  (or pytest): the driver's self-test against fake modules, plus frame checks."""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ti5_wrist as t  # noqa: E402


def test_selftest():
    assert t.selftest(t.load_config()) == 0


def test_frames_match_the_manual():
    # 7.5.1's example: 1000000 counts, little-endian
    assert t.frame(t.SET_POSITION_FB, 1000000)[1:] == bytes.fromhex("40420f00")
    assert t.frame(t.DISABLE) == b"\x02"
    assert t.parse_int(bytes.fromhex("0a00000100"), t.GET_ERRORS) == 0x00010000   # 8.2's example: encoder error
    assert "encoder" in t.errors_text(0x00010000)
    assert t.parse_feedback(struct.pack("<hhi", -5, 300, -262144)) == (-5, 300, -262144)


def test_counts_and_angles():
    j = t.Joint("x", {"can_id": 1, "sign": -1.0, "zero_rad": 0.3})
    for q in (-0.15, 0.0, 0.1):
        assert abs(j.from_counts(j.to_counts(q)) - q) < 1e-4
    assert j.to_counts(0.0) == round(0.3 / (2 * 3.141592653589793) * t.COUNTS_PER_TURN)


def test_forbidden():
    for cmd in (0x0D, 0x0F, 0x2E, 0x3A, 0x3F):
        try:
            t.frame(cmd, 0)
        except ValueError:
            continue
        raise AssertionError("0x%02X allowed" % cmd)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and name != "test_selftest":
            fn()
            print(name, "ok")
    test_selftest()

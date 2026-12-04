"""The live target for a general policy: Rokoko Studio stream -> T1 pose (retargeted every frame) -> policy target.

Shared by lindy_follow.py (MuJoCo, laptop) and lindy_live.py (Lindy). Needs numpy, MuJoCo and Booster's
T1_23dof.xml (rokoko_to_t1.py's IK); no training packages, so it also runs on the robot.

The stream is the same Custom JSON stream as t1_arm_follow and rokoko_to_t1 record (UDP 14043). Retargeting
is rokoko_to_t1.py's, frame by frame: CALIBRATION_SECONDS of you standing still and straight, feet flat,
take the place of a recorded take's first frame (heading, origin, upright, scale, floor).
"""
import socket
import time

import numpy as np

import rokoko_to_t1 as rt
from quat import quat_conj, quat_mul, yaw_quat

CALIBRATION_SECONDS = 1.0
PORT = rt.PORT
MAX_GAP = rt.MAX_GAP  # s without a suit frame before the stream counts as lost


class StreamLost(RuntimeError):
    pass


class SuitStream:
    """Rokoko Studio's Custom stream on a UDP port: the newest frame of one actor's bones, never a backlog."""

    def __init__(self, port=PORT, actor=None):
        self.actor = actor
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("", port))
        self.sock.setblocking(False)
        self.last_time = time.monotonic()

    def poll(self):
        """The newest frame waiting on the socket ({bone: (x, y, z)} in Rokoko's world), or None. Never blocks."""
        packet = None
        try:
            while True:
                packet, _ = self.sock.recvfrom(1 << 17)
        except (BlockingIOError, ConnectionResetError):  # Windows reports stray ICMP errors on UDP sockets
            pass
        if packet is None:
            if time.monotonic() - self.last_time > MAX_GAP:
                raise StreamLost("no suit frame for %.2f s" % (time.monotonic() - self.last_time))
            return None
        _, body = rt.find_actor(rt.decode(packet), self.actor)
        if body is None:
            raise StreamLost("the stream has no actor with all of: " + ", ".join(rt.BONES))
        self.last_time = time.monotonic()
        return {b: tuple(body[b]["position"][k] for k in "xyz") for b in rt.BONES}

    def wait(self):
        """The next frame, waiting for it (up to MAX_GAP)."""
        while True:
            bones = self.poll()
            if bones is not None:
                return bones
            time.sleep(0.001)

    def calibrate(self, seconds=CALIBRATION_SECONDS):
        """{bone: [(x, y, z), ...]} over `seconds` of the operator standing still and straight."""
        self.last_time = time.monotonic()
        frames, start = [], time.monotonic()
        while time.monotonic() - start < seconds:
            frames.append(self.wait())
        return {b: [f[b] for f in frames] for b in rt.BONES}

    def close(self):
        self.sock.close()


class LiveRetargeter:
    """rokoko_to_t1's retargeting one stream frame at a time. Built from calibration frames; each call turns
    one frame of bone positions into a T1 qpos (30,): root x y z, root quaternion w x y z, 23 joints."""

    def __init__(self, calibration):
        self.robot = rt.T1()
        self.first = {b: np.median(np.asarray(v, float), axis=0) for b, v in calibration.items()}
        pos = rt.to_robot_axes({b: np.asarray(v, float) for b, v in calibration.items()})
        self.scale = self.robot.leg_length / rt.human_leg_length(pos)
        q0 = self.robot.solve(rt.human_targets(self._axes(self.first), self.scale), 0, iterations=200)
        self.floor = self.robot.lowest_sole(q0)
        self.robot.d.qpos[:] = q0

    def _axes(self, bones):
        """Robot axes for [calibration frame, this frame]: to_robot_axes and human_targets take their
        reference (heading, origin, upright) from the first row, as in a recorded take."""
        return rt.to_robot_axes({b: np.stack([self.first[b], np.asarray(bones[b], float)]) for b in self.first})

    def __call__(self, bones):
        q = self.robot.solve(rt.human_targets(self._axes(bones), self.scale), 1).copy()
        q[2] -= self.floor
        return q


class LiveTarget:
    """T1 qpos stream -> the policy's target: joint angles and speeds in Isaac Lab order (`sim2mj` maps them)
    and trunk orientation relative to the first frame's heading. Speeds are backward differences over `dt`:
    nothing looks ahead."""

    def __init__(self, sim2mj, dt):
        self.sim2mj = np.asarray(sim2mj)
        self.dt = dt
        self.prev = None
        self.inv_yaw = None

    def __call__(self, qpos):
        q = np.asarray(qpos[3:7], float)
        if self.inv_yaw is None:
            self.inv_yaw = quat_conj(yaw_quat(q))
        joints = np.asarray(qpos[7:], float)[self.sim2mj]
        speed = np.zeros(len(joints)) if self.prev is None else (joints - self.prev) / self.dt
        self.prev = joints
        return joints, speed, quat_mul(self.inv_yaw, q)

"""Head camera -> YOLO -> 3D ball -> tracker -> torso-frame ball, sent over UDP.

Runs as its own process next to deploy.py (the policy runs in a subprocess,
so it reads the ball from a localhost UDP socket, see goalkeeper.py):

    # on the robot, from the booster_deploy root, ROS 2 sourced
    ros2 topic list | grep -iE "image|camera"      # find the topics first
    python -m tasks.goalkeeper.ball_camera_node --weights best.pt \
        --rgb <rgb topic> --depth <depth topic or ''> --info <camera_info topic or ''>

Frames: odometry frame = gravity aligned, origin on the ground under the
torso, yaw zeroed at start. The robot is assumed to stay in place
(TRUNK_Z); head yaw/pitch come from /low_state, so head motion is handled.
"""

from __future__ import annotations

import argparse
import bisect
import math
import os
import socket
import struct
import time

import numpy as np
import torch

from .vision import camera
from .vision.realtime import RealtimeBallInput

PORT = 15500
PACKET = struct.Struct("<d3f?")  # send time, x, y, z (torso frame), seen
TRUNK_Z = 0.51  # standing trunk height in the training pose
HEAD1_IN_TRUNK = (0.0056, 0.0, 0.2149)  # k1.xml Head_1
HEAD2_IN_HEAD1 = (0.0, 0.0, 0.033)  # k1.xml Head_2
HEAD_YAW, HEAD_PITCH = 0, 1  # indices in motor_state_serial


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)


class BallCameraCore:
    """ROS-free part: robot state buffer, camera pose, detector, tracker."""

    def __init__(self, detector, device="cpu"):
        self.ball = RealtimeBallInput(detector, device=device)
        self.states: list[tuple[float, np.ndarray, np.ndarray]] = []  # stamp, rpy, head q
        self.yaw0 = None
        self.frames = self.detections = 0

    def torso(self, rpy):
        if self.yaw0 is None:
            self.yaw0 = float(rpy[2])
        r = rot_z(float(rpy[2]) - self.yaw0) @ rot_y(float(rpy[1])) @ rot_x(float(rpy[0]))
        return np.array([0.0, 0.0, TRUNK_Z], np.float32), r

    def on_state(self, stamp, rpy, head_q):
        self.states.append((stamp, np.asarray(rpy, np.float32), np.asarray(head_q, np.float32)))
        if len(self.states) > 400:
            del self.states[:200]

    def state_at(self, stamp):
        if not self.states:
            return None
        i = bisect.bisect_left([s[0] for s in self.states], stamp)
        i = min(max(i, 0), len(self.states) - 1)
        if i > 0 and abs(self.states[i - 1][0] - stamp) < abs(self.states[i][0] - stamp):
            i -= 1
        return self.states[i]

    def camera_pose(self, rpy, head_q):
        t_pos, t_rot = self.torso(rpy)
        h1 = t_pos + t_rot @ np.array(HEAD1_IN_TRUNK, np.float32)
        r1 = t_rot @ rot_z(float(head_q[0]))
        h2 = h1 + r1 @ np.array(HEAD2_IN_HEAD1, np.float32)
        r2 = r1 @ rot_y(float(head_q[1]))
        pos, rot = camera.camera_pose(torch.from_numpy(h2), torch.from_numpy(r2))
        return pos.numpy(), rot.numpy()

    def on_frame(self, rgb, depth, stamp):
        st = self.state_at(stamp)
        if st is None:
            return False
        cam_pos, cam_rot = self.camera_pose(st[1], st[2])
        self.frames += 1
        ok = self.ball.on_frame(rgb, depth, stamp, cam_pos, cam_rot)
        self.detections += int(ok)
        return ok

    def query(self, now):
        if not self.states:
            return np.zeros(3, np.float32), False
        t_pos, t_rot = self.torso(self.states[-1][1])
        local, seen = self.ball.query(now, t_pos, t_rot)
        return local.cpu().numpy().astype(np.float32), seen


def image_to_numpy(msg):
    enc = msg.encoding.lower()
    buf = np.frombuffer(msg.data, np.uint8)
    if enc in ("rgb8", "bgr8", "rgba8", "bgra8"):
        ch = 4 if enc.endswith("a8") else 3
        im = buf.reshape(msg.height, msg.step)[:, : msg.width * ch].reshape(msg.height, msg.width, ch)
        im = im[..., :3]
        return np.ascontiguousarray(im[..., ::-1] if enc.startswith("bgr") else im)
    if enc in ("16uc1", "mono16"):
        d = buf.view(np.uint16).reshape(msg.height, msg.step // 2)[:, : msg.width]
        return d.astype(np.float32) / 1000.0
    if enc == "32fc1":
        d = buf.view(np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width]
        return np.nan_to_num(d.copy(), nan=0.0, posinf=0.0)
    raise ValueError(f"unsupported image encoding {msg.encoding}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--depth", default="", help="registered depth topic; '' = size ranging only")
    ap.add_argument("--info", default="", help="CameraInfo topic for intrinsics; '' = defaults")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--save-frames", default="", help="dir to save every 5th RGB frame (YOLO data)")
    a = ap.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from booster_interface.msg import LowState

    from .vision.detectors import YoloDetector

    core = BallCameraCore(YoloDetector(a.weights, conf=a.conf))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    latest_depth = {"im": None, "stamp": -1.0}
    if a.save_frames:
        os.makedirs(a.save_frames, exist_ok=True)

    rclpy.init()
    node = Node("goalkeeper_ball_camera")
    log = node.get_logger()

    def now():
        return node.get_clock().now().nanoseconds * 1e-9

    def stamp_of(msg):
        s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        t = now()
        # Camera clocks that are not ROS time: fall back to a nominal latency.
        return s if 0.0 <= t - s < 0.5 else t - 0.05

    def on_low_state(msg):
        q = [m.q for m in msg.motor_state_serial]
        core.on_state(now(), list(msg.imu_state.rpy), (q[HEAD_YAW], q[HEAD_PITCH]))

    def on_info(msg):
        k = msg.k
        camera.FX, camera.FY, camera.CX, camera.CY = float(k[0]), float(k[4]), float(k[2]), float(k[5])
        camera.WIDTH, camera.HEIGHT = int(msg.width), int(msg.height)

    def on_depth(msg):
        latest_depth["im"] = image_to_numpy(msg)
        latest_depth["stamp"] = stamp_of(msg)

    def on_rgb(msg):
        rgb = image_to_numpy(msg)
        stamp = stamp_of(msg)
        depth = latest_depth["im"]
        if depth is not None and (depth.shape != rgb.shape[:2] or abs(latest_depth["stamp"] - stamp) > 0.05):
            depth = None
        core.on_frame(rgb, depth, stamp)
        if a.save_frames and core.frames % 5 == 0:
            import cv2

            cv2.imwrite(os.path.join(a.save_frames, f"{stamp:.3f}.jpg"), rgb[..., ::-1])

    def tick():
        local, seen = core.query(now())
        sock.sendto(PACKET.pack(time.time(), *local.tolist(), seen), ("127.0.0.1", a.port))

    def report():
        local, seen = core.query(now())
        log.info(
            f"frames {core.frames} detections {core.detections} "
            f"seen {seen} ball_local {np.round(local, 2).tolist()} "
            f"fx {camera.FX:.1f} {camera.WIDTH}x{camera.HEIGHT}"
        )

    node.create_subscription(LowState, "/low_state", on_low_state, 10)
    node.create_subscription(Image, a.rgb, on_rgb, qos_profile_sensor_data)
    if a.depth:
        node.create_subscription(Image, a.depth, on_depth, qos_profile_sensor_data)
    if a.info:
        node.create_subscription(CameraInfo, a.info, on_info, qos_profile_sensor_data)
    node.create_timer(0.02, tick)
    node.create_timer(1.0, report)
    log.info(f"ball camera running, sending to 127.0.0.1:{a.port}")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

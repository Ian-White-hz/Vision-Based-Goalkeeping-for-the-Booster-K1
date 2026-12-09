"""K1 goalkeeper policy for booster_deploy.

Copy this folder to booster_deploy/tasks/goalkeeper/. It mirrors the training
observation in booster_mjlab/tasks/goalkeeper/source/state.py (SourceState.actor):

    one frame (75) = ball_local(3), ang_vel*0.25, projected_gravity,
                     q - q_default, dq*0.05, last_action
    policy input   = last 10 frames, oldest first (750)
    joint target   = q_default + 0.25 * action

Joint order is K1_JOINT_ORDER, which equals booster_deploy's K1 joint_names.

Ball input: training zeroes the ball while it is not in flight in front of the
robot, so a missing ball is exactly 0. Set `controller.ball_local` (torso
frame, metres, gravity-aligned is fine for small tilts) from your detector or
mocap thread to feed a ball; leave it None for blind standing tests.
On the robot the policy runs in a subprocess, so instead set
`ball_udp_port` and run ball_camera_node.py, which sends the ball over UDP.
"""

from __future__ import annotations

from dataclasses import MISSING
import os
import socket
import struct
import time

import torch

from booster_deploy.controllers.base_controller import BaseController, Policy
from booster_deploy.controllers.controller_cfg import PolicyCfg
from booster_deploy.utils.isaaclab import math as lab_math
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.policy_runner import create_policy_runner

NUM_JOINTS = 22
FRAME = 75
HISTORY = 10
BALL_VISIBLE_X = 6.3  # source settings.BALL_VISIBLE_X
BALL_PACKET = struct.Struct("<d3f?")  # same as ball_camera_node.PACKET
BALL_STALE_S = 0.1


class GoalkeeperPolicy(Policy):
    def __init__(self, cfg: GoalkeeperPolicyCfg, controller: BaseController):
        super().__init__(cfg, controller)
        self.cfg = cfg
        self.robot = controller.robot
        self.device = torch.device(cfg.device)
        path = cfg.checkpoint_path
        if not os.path.isabs(path):
            path = os.path.join(self.task_path, path)
        self._model = create_policy_runner(path, self.device)
        self.robot.data.to(self.device)
        self.default_joint_pos = self.robot.default_joint_pos.to(self.device)
        assert self.default_joint_pos.numel() == NUM_JOINTS
        self.gravity_w = torch.tensor([0.0, 0.0, -1.0], device=self.device)
        self.history = torch.zeros(HISTORY * FRAME, device=self.device)
        self.last_action = torch.zeros(NUM_JOINTS, device=self.device)
        self.hold_pos = self.default_joint_pos.clone()
        self.step = 0
        self.ball_last_x = 0.0
        # External ball feed (torso frame). None = no ball.
        if not hasattr(controller, "ball_local"):
            controller.ball_local = None
        self.sock = None
        if cfg.ball_udp_port is not None:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind(("127.0.0.1", cfg.ball_udp_port))
            self.sock.setblocking(False)
            self.udp_ball, self.udp_time = None, 0.0
            print(f"[goalkeeper] reading ball from udp 127.0.0.1:{cfg.ball_udp_port}")

    def _poll_udp(self) -> None:
        while True:
            try:
                data = self.sock.recv(64)
            except BlockingIOError:
                break
            sent, x, y, z, seen = BALL_PACKET.unpack(data)
            self.udp_ball = (x, y, z) if seen else None
            self.udp_time = sent  # time.time() of the sender, same machine
        if time.time() - self.udp_time > BALL_STALE_S:
            self.udp_ball = None
        self.controller.ball_local = self.udp_ball

    def reset(self) -> None:
        self.history.zero_()
        self.last_action.zero_()
        self.hold_pos = self.robot.data.joint_pos.to(self.device).clone()
        self.step = 0
        self.ball_last_x = 0.0
        self.log = {"t": [], "obs": [], "action": [], "target": []}
        self.log_file = None
        if self.cfg.log_dir:
            d = self.cfg.log_dir if os.path.isabs(self.cfg.log_dir) else os.path.join(self.task_path, self.cfg.log_dir)
            os.makedirs(d, exist_ok=True)
            self.log_file = os.path.join(d, time.strftime("gk_%Y%m%d_%H%M%S.npz"))
            print(f"[goalkeeper] logging to {self.log_file}")

    def _record(self, obs, action, target) -> None:
        if self.log_file is None:
            return
        self.log["t"].append(time.time())
        self.log["obs"].append(obs.cpu().numpy())
        self.log["action"].append(action.cpu().numpy())
        self.log["target"].append(target.cpu().numpy())
        # Saved often: the process may be killed when the robot falls.
        if len(self.log["t"]) % 10 == 0 or not self.controller.is_running:
            import numpy as np

            np.savez(self.log_file, **{k: np.stack(v) for k, v in self.log.items()})

    def _ball(self) -> torch.Tensor:
        if self.sock is not None:
            self._poll_udp()
        b = getattr(self.controller, "ball_local", None)
        out = torch.zeros(3, device=self.device)
        if b is None:
            self.ball_last_x = 0.0
            return out
        b = torch.as_tensor(b, dtype=torch.float32, device=self.device).reshape(3)
        x, y, z = b.tolist()
        # Same "flying" gate as training: in front, inside the visible box,
        # and approaching.
        flying = (
            0.05 < x < BALL_VISIBLE_X
            and -2.0 < y < 2.0
            and z < 1.8
            and (x < self.ball_last_x or self.ball_last_x == 0.0)
        )
        self.ball_last_x = x
        return b if flying else out

    def compute_observation(self) -> torch.Tensor:
        d = self.robot.data
        gravity = lab_math.quat_apply_inverse(d.root_quat_w, self.gravity_w)
        if self.cfg.enable_safety_fallback and gravity[2] > -0.5:
            print("\n[goalkeeper] torso tilted past 60 deg, stopping policy.")
            self.controller.stop()
        return torch.cat(
            [
                self._ball(),
                d.root_ang_vel_b * 0.25,
                gravity,
                d.joint_pos - self.default_joint_pos,
                d.joint_vel * 0.05,
                self.last_action,
            ]
        ).clamp(-100.0, 100.0)

    def inference(self) -> torch.Tensor:
        obs = self.compute_observation()
        self.history = torch.cat([self.history[FRAME:], obs])
        with torch.no_grad():
            action = self._model(self.history.unsqueeze(0)).reshape(-1)
        action = action.clamp(-100.0, 100.0)
        self.last_action.copy_(action)
        self.step += 1
        if self.cfg.episode_steps is not None and self.step >= self.cfg.episode_steps:
            print(f"\n[goalkeeper] episode finished ({self.step} steps), stopping.")
            self.controller.stop()
        if self.step <= self.cfg.hold_steps:
            # Training holds the start pose for the first 3..10 steps.
            target = self.hold_pos
        else:
            target = self.default_joint_pos + self.cfg.action_scale * action
        self._record(obs, action, target)
        return target


@configclass
class GoalkeeperPolicyCfg(PolicyCfg):
    constructor = GoalkeeperPolicy
    checkpoint_path: str = MISSING  # type: ignore
    action_scale: float = 0.25
    hold_steps: int = 5
    # 150 = training episode (3 s). None runs until stopped (standing tests).
    episode_steps: int | None = 150
    # None: ball from controller.ball_local (sim). Port: from ball_camera_node.
    ball_udp_port: int | None = None
    # Per-step obs/action/target npz (relative to the task folder). '' = off.
    log_dir: str = "logs"

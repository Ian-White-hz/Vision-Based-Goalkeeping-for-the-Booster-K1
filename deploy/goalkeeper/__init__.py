"""K1 goalkeeper tasks for booster_deploy (copy this folder to tasks/goalkeeper/).

    python scripts/deploy.py --task k1_goalkeeper_stand --mujoco   # blind, runs until stopped
    python scripts/deploy.py --task k1_goalkeeper --mujoco         # one 3 s episode, then exit
    python scripts/deploy.py --task k1_goalkeeper_camera           # ball from ball_camera_node.py
    python scripts/deploy.py --task k1_goalkeeper_hold             # diagnostic: hold pose, policy gains

Gains and default pose are the training values from
booster_mjlab (k1_constants.py HOME_KEYFRAME + source/config.py actuators).
"""

from booster_deploy.controllers.controller_cfg import ControllerCfg
from booster_deploy.robots.k1 import K1_CFG
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task

from .goalkeeper import GoalkeeperPolicy, GoalkeeperPolicyCfg

# Order = K1_CFG.joint_names: head yaw/pitch, L arm (sh pitch, sh roll,
# elbow pitch, elbow yaw), R arm, L leg (hip p/r/y, knee, ankle p/r), R leg.
DEFAULT_POS = [
    0.0, 0.0,
    0.0, -1.4, 0.0, -0.4,
    0.0, 1.4, 0.0, 0.4,
    -0.4, 0.0, 0.0, 0.8, -0.4, 0.0,
    -0.4, 0.0, 0.0, 0.8, -0.4, 0.0,
]
KP = [
    4.0, 4.0,
    10.0, 10.0, 10.0, 10.0,
    10.0, 10.0, 10.0, 10.0,
    80.0, 80.0, 80.0, 80.0, 50.0, 50.0,
    80.0, 80.0, 80.0, 80.0, 50.0, 50.0,
]
KD = [
    0.25, 0.25,
    1.0, 1.0, 0.3, 1.0,
    1.0, 1.0, 0.3, 1.0,
    4.0, 4.0, 4.0, 4.0, 2.0, 2.0,
    4.0, 4.0, 4.0, 4.0, 2.0, 2.0,
]


@configclass
class K1GoalkeeperCfg(ControllerCfg):
    # X starts the official K1 walking policy (zero command) to stand; A hands
    # over to the goalkeeper, which crouches into its own pose. "standing"
    # (PD interpolation into the crouch with prepare gains) fell on the real
    # robot on 2026-12-03, while it was fine in MuJoCo.
    robot = K1_CFG.replace(  # type: ignore
        prepare_mode="walking",
        default_joint_pos=DEFAULT_POS,
        joint_stiffness=KP,
        joint_damping=KD,
    )
    policy: GoalkeeperPolicyCfg = GoalkeeperPolicyCfg(
        checkpoint_path="models/k1_goalkeeper.onnx",  # .pt was saved by torch 2.11; robot has 2.7
    )

    def __post_init__(self):
        super().__post_init__()
        self.mujoco.init_pos = [0.0, 0.0, 0.5125]


@configclass
class K1GoalkeeperStandCfg(K1GoalkeeperCfg):
    def __post_init__(self):
        super().__post_init__()
        self.policy.episode_steps = None


@configclass
class K1GoalkeeperHoldCfg(K1GoalkeeperCfg):
    """Diagnostic: hold the start pose with the policy gains, network runs but is ignored."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.episode_steps = None
        self.policy.hold_steps = 10**9


@configclass
class K1GoalkeeperCameraCfg(K1GoalkeeperCfg):
    """Ball from ball_camera_node.py over UDP; runs until stopped."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.episode_steps = None
        self.policy.ball_udp_port = 15500


register_task("k1_goalkeeper", K1GoalkeeperCfg())
register_task("k1_goalkeeper_stand", K1GoalkeeperStandCfg())
register_task("k1_goalkeeper_camera", K1GoalkeeperCameraCfg())
register_task("k1_goalkeeper_hold", K1GoalkeeperHoldCfg())

__all__ = ["GoalkeeperPolicy", "GoalkeeperPolicyCfg"]

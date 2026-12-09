"""Headless sim2sim of booster_deploy goalkeeper tasks (no viewer, no ball).

    python deploy/sim2sim_stand.py k1_goalkeeper_stand 500 [deploy|train]
"""
import sys, os, importlib, numpy as np, torch
BD = os.environ["BOOSTER_DEPLOY_DIR"]  # clone of booster_deploy with tasks/goalkeeper copied in
BA = os.environ["BOOSTER_ASSETS_DIR_SRC"]  # booster_assets/src
sys.path[:0] = [BD, BA]
os.chdir(BD)
from booster_deploy.controllers.mujoco_controller import MujocoController
importlib.import_module("tasks.goalkeeper")
from booster_deploy.utils.registry import get_task
import mujoco

task, steps = sys.argv[1], int(sys.argv[2])
limits = sys.argv[3] if len(sys.argv) > 3 else "deploy"
cfg = get_task(task)
if limits == "train":
    cfg.robot.effort_limit = [6,6, 14,14,14,14, 14,14,14,14, 68,76,38.3,112,38.3,38.3, 68,76,38.3,112,38.3,38.3]
c = MujocoController(cfg)
c.update_state(); c.start()
zs, tilts, acts, taus = [], [], [], []
for i in range(steps):
    if not c.is_running: break
    c.update_state()
    t = c.policy_step()
    c.ctrl_step(t)
    q = c.mj_data.qpos
    zs.append(q[2])
    g = c.policy.compute_observation  # noqa
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q[3:7]); tilts.append(np.degrees(np.arccos(np.clip(R[8], -1, 1))))
    acts.append(c.policy.last_action.abs().max().item())
    taus.append(np.abs(c.mj_data.ctrl).max())
print(f"{task} limits={limits}: ran {len(zs)} steps, running={c.is_running}")
print(f"  base z  start {zs[0]:.3f} min {min(zs):.3f} end {zs[-1]:.3f}")
print(f"  tilt deg max {max(tilts):.1f} end {tilts[-1]:.1f}")
print(f"  |action| max {max(acts):.2f}  |ctrl| max {max(taus):.1f}")
q = c.mj_data.qpos[7:]; print("  joint err vs default (max)", np.abs(q - np.array(cfg.robot.default_joint_pos)).max().round(3))

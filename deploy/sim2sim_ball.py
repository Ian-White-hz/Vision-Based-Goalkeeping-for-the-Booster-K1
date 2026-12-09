"""Sim2sim with shots: booster_deploy MujocoController + official K1_22dof.xml
+ kinematic (mocap) ball on the training shot distribution. Ball position
(truth) is fed to the policy via controller.ball_local.

    python deploy/sim2sim_ball.py 50 [deploy|train]
"""
import sys, os, importlib, numpy as np, torch, mujoco
BD = os.environ["BOOSTER_DEPLOY_DIR"]  # clone of booster_deploy with tasks/goalkeeper copied in
BA = os.environ["BOOSTER_ASSETS_DIR_SRC"]  # booster_assets/src
sys.path[:0] = [BD, BA]
os.chdir(BD)
from booster_deploy.controllers.mujoco_controller import MujocoController
importlib.import_module("tasks.goalkeeper")
from booster_deploy.utils.registry import get_task
from booster_assets import BOOSTER_ASSETS_DIR
from booster_mjlab.tasks.goalkeeper.source.events import sample_region_shots
from booster_mjlab.tasks.goalkeeper.source.settings import REGIONS

per_region = int(sys.argv[1]); limits = sys.argv[2] if len(sys.argv) > 2 else "deploy"
spec = mujoco.MjSpec.from_file(f"{BOOSTER_ASSETS_DIR}/robots/K1/K1_22dof.xml")
b = spec.worldbody.add_body(name="ball", mocap=True, pos=[6, 0, 0.5])
b.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.1, 0, 0], contype=0, conaffinity=0, rgba=[1, .5, 0, 1])
xml = f"{BOOSTER_ASSETS_DIR}/robots/K1/K1_22dof_ball.xml"
m0 = spec.compile(); open(xml, "w").write(spec.to_xml())
torch.manual_seed(0)
cfg = get_task("k1_goalkeeper")
cfg.robot.mjcf_path = xml
if limits == "train":
    cfg.robot.effort_limit = [6,6, 14,14,14,14, 14,14,14,14, 68,76,38.3,112,38.3,38.3, 68,76,38.3,112,38.3,38.3]
c = MujocoController(cfg)
m, d = c.mj_model, c.mj_data
ball_g = m.geom("ball").id
arm_bodies = {m.body(n).id for n in [m.body(i).name for i in range(m.nbody)] if any(k in n for k in ("shoulder", "elbow"))}
arm_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in arm_bodies]
fromto = np.zeros(6)
res = {r: [] for r in range(6)}
bounds = torch.tensor(REGIONS)
for r in range(6):
    start, vel, target = sample_region_shots(bounds[[r] * per_region], torch.full((per_region,), r))
    for k in range(per_region):
        mujoco.mj_resetData(m, d)
        d.qpos[:3] = cfg.mujoco.init_pos; d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[7:] = cfg.robot.default_joint_pos; mujoco.mj_forward(m, d)
        p0, v0 = start[k].numpy(), vel[k].numpy()
        c.ball_local = None
        c.update_state(); c.start()
        touch, mind, fell, zmin = False, 9.0, False, 9.0
        for i in range(150):
            if not c.is_running: fell = True; break
            t = i * cfg.policy_dt
            pb = p0 + v0 * t + 0.5 * np.array([0, 0, -9.81]) * t * t
            d.mocap_pos[0] = pb
            R = d.xmat[1].reshape(3, 3)
            c.ball_local = (R.T @ (pb - d.xpos[1])).astype(np.float32)
            c.update_state()
            c.ctrl_step(c.policy_step())
            mujoco.mj_forward(m, d)
            for g in arm_geoms:
                dist = mujoco.mj_geomDistance(m, d, ball_g, g, 0.5, fromto)
                mind = min(mind, dist)
            zmin = min(zmin, d.qpos[2])
        touch = mind < 0.005
        res[r].append((touch, mind, fell, zmin))
names = ["mid-L", "mid-R", "high-L", "high-R", "low-L", "low-R"]
print(f"limits={limits}, {per_region} shots/region (train eval for model_12000 touch: .85 .96 .45 .24 .88 .95)")
for r in range(6):
    a = np.array(res[r], dtype=float)
    print(f"  {names[r]:7s} touch {a[:,0].mean():.2f}  median min-dist {np.median(a[:,1]):.3f} m  safety-stop {a[:,2].mean():.2f}  min base z {a[:,3].min():.3f}")

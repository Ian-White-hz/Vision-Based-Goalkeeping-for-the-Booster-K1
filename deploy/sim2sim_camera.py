"""Sim2sim with the camera pipeline: rendered head RGB-D -> YOLO -> tracker ->
ball_camera_node.BallCameraCore -> policy (no ground-truth ball). Otherwise as
sim2sim_ball.py: booster_deploy MujocoController + official K1_22dof.xml
+ kinematic (mocap) ball on the training shot distribution. Ball position
(truth) is fed to the policy via controller.ball_local.

    MUJOCO_GL=egl python deploy/sim2sim_camera.py 20 <abs path to yolo best.pt | geom> [deploy|train]
    (geom: box projected from MuJoCo's camera pose, no rendering; checks FK + tracker)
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

per_region = int(sys.argv[1]); weights = sys.argv[2]; limits = sys.argv[3] if len(sys.argv) > 3 else "deploy"
from tasks.goalkeeper.ball_camera_node import BallCameraCore
from tasks.goalkeeper.vision import camera as vcam
from tasks.goalkeeper.vision.detectors import YoloDetector
class ProjectDetector:
    """Box of the true ball projected with MuJoCo's own camera pose (checks our FK)."""
    box = None
    def __call__(self, rgb, seg=None):
        if self.box is None:
            return torch.zeros(1, 4), torch.zeros(1, dtype=torch.bool)
        return torch.tensor([self.box], dtype=torch.float32), torch.ones(1, dtype=torch.bool)
GEOM = weights == "geom"
detector = ProjectDetector() if GEOM else YoloDetector(weights)
spec = mujoco.MjSpec.from_file(f"{BOOSTER_ASSETS_DIR}/robots/K1/K1_22dof.xml")
b = spec.worldbody.add_body(name="ball", mocap=True, pos=[6, 0, 0.5])
b.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.1, 0, 0], contype=0, conaffinity=0, rgba=[.95, .95, .95, 1])
head = spec.body("aahead_pitch_link")
head.add_camera(name="head_cam", pos=list(vcam.MOUNT_POS), quat=list(vcam.mount_quat()), fovy=vcam.VFOV_DEG)
xml = f"{BOOSTER_ASSETS_DIR}/robots/K1/K1_22dof_ball_cam.xml"
m0 = spec.compile(); open(xml, "w").write(spec.to_xml())
torch.manual_seed(0)
cfg = get_task("k1_goalkeeper")
cfg.robot.mjcf_path = xml
if limits == "train":
    cfg.robot.effort_limit = [6,6, 14,14,14,14, 14,14,14,14, 68,76,38.3,112,38.3,38.3, 68,76,38.3,112,38.3,38.3]
c = MujocoController(cfg)
m, d = c.mj_model, c.mj_data
m.vis.global_.offwidth, m.vis.global_.offheight = vcam.WIDTH, vcam.HEIGHT
if not GEOM:
    rgb_r = mujoco.Renderer(m, vcam.HEIGHT, vcam.WIDTH); dep_r = mujoco.Renderer(m, vcam.HEIGHT, vcam.WIDTH); dep_r.enable_depth_rendering()
cam_id = m.camera("head_cam").id
CV_FROM_MJ = np.diag([1.0, -1.0, -1.0])
def project_box(pb):
    p = (d.cam_xmat[cam_id].reshape(3, 3) @ CV_FROM_MJ).T @ (pb - d.cam_xpos[cam_id])
    if p[2] < 0.2: return None
    dist = np.linalg.norm(p); half = np.arcsin(0.1 / dist)
    u = vcam.CX + vcam.FX * p[0] / p[2]; v = vcam.CY + vcam.FY * p[1] / p[2]
    r = vcam.FX * np.tan(half) * dist / p[2]
    if not (0 <= u < vcam.WIDTH and 0 <= v < vcam.HEIGHT) or r < 1.5: return None
    return [u - r, v - r, u + r, v + r]
from scipy.spatial.transform import Rotation
errs, seen_n, det_n, frame_n = [], 0, 0, 0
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
        core = BallCameraCore(detector)
        c.update_state(); c.start()
        touch, mind, fell, zmin = False, 9.0, False, 9.0
        for i in range(150):
            if not c.is_running: fell = True; break
            t = i * cfg.policy_dt
            pb = p0 + v0 * t + 0.5 * np.array([0, 0, -9.81]) * t * t
            d.mocap_pos[0] = pb
            mujoco.mj_forward(m, d)
            rpy = Rotation.from_quat(d.qpos[3:7], scalar_first=True).as_euler("xyz")
            core.on_state(t, rpy, d.qpos[7:9])
            if int(t * 30) != int((t - cfg.policy_dt) * 30) or i == 0:
                if GEOM:
                    detector.box = project_box(pb)
                    det_n += core.on_frame(np.zeros((1, 1, 3), np.uint8), None, t)
                else:
                    rgb_r.update_scene(d, "head_cam"); dep_r.update_scene(d, "head_cam")
                    det_n += core.on_frame(rgb_r.render().copy(), dep_r.render().copy(), t)
                frame_n += 1
            local, seen = core.query(t)
            c.ball_local = local if seen else None
            R = d.xmat[1].reshape(3, 3); truth = R.T @ (pb - d.xpos[1])
            if seen:
                seen_n += 1; errs.append(np.linalg.norm(local - truth))
            c.update_state()
            c.ctrl_step(c.policy_step())
            mujoco.mj_forward(m, d)
            for g in arm_geoms:
                dist = mujoco.mj_geomDistance(m, d, ball_g, g, 0.5, fromto)
                mind = min(mind, dist)
            zmin = min(zmin, d.qpos[2])
        touch = mind < 0.005
        res[r].append((touch, mind, fell, zmin))
e = np.array(errs); print(f"camera: frames {frame_n} detections {det_n} ({det_n/max(frame_n,1):.2f}); tracker valid steps {seen_n}; ball error median {np.median(e):.3f} m p90 {np.percentile(e,90):.3f} m")
names = ["mid-L", "mid-R", "high-L", "high-R", "low-L", "low-R"]
print(f"limits={limits}, {per_region} shots/region (train eval for model_12000 touch: .85 .96 .45 .24 .88 .95)")
for r in range(6):
    a = np.array(res[r], dtype=float)
    print(f"  {names[r]:7s} touch {a[:,0].mean():.2f}  median min-dist {np.median(a[:,1]):.3f} m  safety-stop {a[:,2].mean():.2f}  min base z {a[:,3].min():.3f}")

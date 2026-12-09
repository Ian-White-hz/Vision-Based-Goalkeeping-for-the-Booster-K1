"""CPU MuJoCo rollouts of exported K1 actor, with new independent close cameras.
Uses original training Scene/model, PD limits, 75x10 observation and shot sampler.
CPU replay is for visualization, not a replacement for GPU evaluation metrics.
"""
import os
from pathlib import Path
P=Path(__file__).resolve().parent
(P/'tmp').mkdir(parents=True,exist_ok=True)
(P/'assets').mkdir(parents=True,exist_ok=True)
os.environ['MUJOCO_GL']='egl'
os.environ['LIBGL_ALWAYS_SOFTWARE']='1'
os.environ['__EGL_VENDOR_LIBRARY_FILENAMES']='/usr/share/glvnd/egl_vendor.d/50_mesa.json'
os.environ['TMPDIR']=str(P/'tmp')
import re,json,subprocess
import numpy as np
import torch,mujoco
from PIL import Image,ImageDraw,ImageFont
from mjlab.scene import Scene
from booster_mjlab.tasks.goalkeeper.source.config import env_cfg
from booster_mjlab.tasks.goalkeeper.source.events import sample_region_shots
from booster_mjlab.tasks.goalkeeper.source.settings import EVAL_REGIONS
from booster_mjlab.robots.booster_k1.k1_constants import K1_JOINT_ORDER
ROOT=P.parents[1]
torch.set_num_threads(1)
cfg=env_cfg(num_envs=1,play=True,randomize=False)
scene=Scene(cfg.scene,'cpu')
spec=scene.spec
# Visual changes only: no tiles obscuring motion; a subtle collision-free goal net.
for g in list(spec.geoms):
 if 'region_' in g.name: spec.delete(g)
net=spec.worldbody.add_body(name='presentation_net')
for y in np.linspace(-1,1,17):
 net.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE,fromto=[-.46,float(y),0,-.46,float(y),1.3],size=[.0025,0,0],rgba=[.55,.64,.68,1],contype=0,conaffinity=0)
for z in np.linspace(0,1.3,12):
 net.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE,fromto=[-.46,-1,float(z),-.46,1,float(z)],size=[.0025,0,0],rgba=[.55,.64,.68,1],contype=0,conaffinity=0)
spec.visual.global_.offwidth=1280
spec.visual.global_.offheight=720
spec.visual.headlight.ambient=[.5,.5,.5]
spec.visual.headlight.diffuse=[.7,.7,.7]
m=spec.compile();m.opt.timestep=.005;m.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
m.opt.iterations=100;m.opt.tolerance=1e-8;m.opt.ls_iterations=50
for g in range(m.ngeom):
 if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_PLANE:
  m.geom_matid[g]=-1;m.geom_rgba[g]=[.12,.25,.20,1]
ballid=m.body('ball/football').id
ballgeom=m.geom('ball/football_geom').id
m.geom_rgba[ballgeom]=[1,.35,.06,1]
robotid=m.body('robot/Trunk').id
jids=[m.joint('robot/'+n).id for n in K1_JOINT_ORDER]
qa=m.jnt_qposadr[jids];va=m.jnt_dofadr[jids]
aids=[int(np.where(m.actuator_trnid[:,0]==j)[0][0]) for j in jids]
kp=[];kd=[];limits=[]
for n in K1_JOINT_ORDER:
 a=next(a for a in cfg.scene.entities['robot'].articulation.actuators if any(re.fullmatch(e,n) for e in a.target_names_expr))
 kp.append(a.stiffness);kd.append(a.damping);limits.append(a.effort_limit)
kp,kd,limits=map(np.array,(kp,kd,limits))
q0=m.key_qpos[0,qa].copy()
bq=int(m.jnt_qposadr[m.joint('ball/floating_base_joint').id]);bv=int(m.jnt_dofadr[m.joint('ball/floating_base_joint').id])
actor=torch.jit.load(str(ROOT/'deploy/goalkeeper/models/k1_goalkeeper.pt'),map_location='cpu').eval()

def rollout(region,seed):
 torch.manual_seed(seed)
 start,vel,target=sample_region_shots(torch.tensor(EVAL_REGIONS)[[region]],torch.tensor([region]))
 d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,0)
 d.qpos[bq:bq+3]=start[0].numpy();d.qvel[bv:bv+3]=vel[0].numpy()
 mujoco.mj_forward(m,d)
 history=np.zeros(750,np.float32);action=np.zeros(22);lastx=0.;frames=[d.qpos.copy()]
 contact=False;goal=False;crossed=False;tilt=0;minz=10.;contact_time=None;crossing=None
 for step in range(200):
  R=d.xmat[robotid].reshape(3,3)
  ball=R.T@(d.xpos[ballid]-d.xpos[robotid])
  # Source critic zeros the ball until catchstep < startstep (fixed 5-step startup).
  p=ball if step>5 else np.zeros(3)
  x,y,z=p
  visible=.05<x<6.3 and -2<y<2 and z<1.8 and step<50 and (x<lastx or lastx==0)
  lastx=x
  obs=np.concatenate([p if visible else np.zeros(3),d.qvel[3:6]*.25,R.T@np.array([0,0,-1]),d.qpos[qa]-q0,d.qvel[va]*.05,action]).astype(np.float32)
  history=np.concatenate([history[75:],obs]).clip(-100,100)
  with torch.inference_mode():action=actor(torch.from_numpy(history).unsqueeze(0))[0].numpy().clip(-100,100)
  targetq=q0 if step<5 else q0+.25*action
  for sub in range(4):
   d.ctrl[aids]=np.clip(kp*(targetq-d.qpos[qa])-kd*d.qvel[va],-limits,limits)
   mujoco.mj_step(m,d)
   for c in d.contact:
    if ballgeom in c.geom:
     other=int(c.geom[1] if c.geom[0]==ballgeom else c.geom[0])
     if (m.geom(other).name or '').startswith('robot/'):
      contact=True
      if contact_time is None: contact_time=float(d.time)
   frames.append(d.qpos.copy())
   prev=frames[-2][bq:bq+3];now=frames[-1][bq:bq+3]
   if prev[0]>=-.5 and now[0]<-.5:
    alpha=(-.5-prev[0])/(now[0]-prev[0]);point=prev+alpha*(now-prev)
    crossed=True;crossing=point.tolist()
    goal |= bool(abs(point[1])<1.1 and point[2]<1.4)
  mujoco.mj_forward(m,d)
  b=d.xpos[ballid]
  minz=min(minz,float(d.qpos[2]))
  tilt=max(tilt,float(np.degrees(np.arccos(np.clip(d.xmat[robotid].reshape(3,3)[2,2],-1,1)))))
 return np.array(frames),dict(region=region,seed=seed,robot_contact=contact,goal=goal,max_tilt=tilt,min_root_z=minz,crossed=crossed,crossing=crossing,contact_time=contact_time,ball_final=d.qpos[bq:bq+3].tolist(),ball_vfinal=d.qvel[bv:bv+3].tolist(),target=target[0].tolist())

def unblocked_would_score(region,seed):
 torch.manual_seed(seed)
 start,vel,_=sample_region_shots(torch.tensor(EVAL_REGIONS)[[region]],torch.tensor([region]))
 d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,0)
 d.qpos[:3]=[100,100,1]  # Remove robot from ball path, retain original ball/floor physics.
 d.qpos[bq:bq+3]=start[0].numpy();d.qvel[bv:bv+3]=vel[0].numpy()
 mujoco.mj_forward(m,d)
 prev=d.qpos[bq:bq+3].copy()
 for _ in range(800):
  mujoco.mj_step(m,d);now=d.qpos[bq:bq+3].copy()
  if prev[0]>=-.5 and now[0]<-.5:
   a=(-.5-prev[0])/(now[0]-prev[0]);p=prev+a*(now-prev)
   return bool(abs(p[1])<.9 and .1<p[2]<1.2)
  prev=now
 return False

traces=[];records=[];audit=[]
for region in range(6):
 for attempt in range(400):
  seed=1000+region*10000+attempt
  trace,rec=rollout(region,seed)
  resolved=rec['crossed'] or (rec['ball_final'][0]>1 and rec['ball_vfinal'][0]>.2)
  success=rec['robot_contact'] and not rec['goal'] and resolved and rec['max_tilt']<30 and rec['min_root_z']>.35
  if success:success=unblocked_would_score(region,seed)
  rec['verified_save']=bool(success);audit.append(rec)
  if success:
   traces.append(trace);records.append(rec);print('SELECTED',rec,flush=True)
   np.savez_compressed(P/f'selected_region_{region}.npz',qpos=trace)
   break
  if attempt%25==24:print('Search region',region,'tested',attempt+1,flush=True)
 else:raise RuntimeError(f'No verified successful shot found for region {region}')
(P/'search_audit.json').write_text(json.dumps(audit,indent=2))
np.savez_compressed(P/'fresh_rollouts.npz',**{f'region_{i}':a for i,a in enumerate(traces)})
(P/'provenance.json').write_text(json.dumps({'engine':'CPU MuJoCo, original training scene and exported actor','ball_input':'simulation truth','randomization':False,'checkpoint':'2026-11-17_11-28-20_source_k1_upstream_like_cont/model_12000.pt','startup_hold_steps':5,'selection':'successful highlights, not a random evaluation sample','criterion':'robot contact, no goal with ball-radius margin, resolved ball outcome, max tilt <30 deg, root >.35 m; unblocked counterfactual scores','shots':records},indent=2))
if os.environ.get('K1_DEMO_SAMPLE_ONLY')=='1':raise SystemExit(0)
renderer=mujoco.Renderer(m,height=600,width=640)
cam=mujoco.MjvCamera();cam.azimuth=175;cam.elevation=-12;cam.distance=3.3;cam.lookat[:]=[.1,0,.65]
opt=mujoco.MjvOption();opt.geomgroup[3]=0
rd=mujoco.MjData(m)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',30)
chapters=[]
for cat,title in enumerate(['Mid-height Shots','High Shots','Low Shots']):
 path=P/f'{cat+1:02d}_{title.lower().replace("-", "_").replace(" ","_")}.mp4'
 proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','30','-i','-','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
 # Render each distinct physical frame once; slow replay reuses those rendered frames.
 rendered=[]
 for fi in range(120):
  ix=min(round(fi/30/.005),800)
  frame=Image.new('RGB',(1280,720),(17,27,43));draw=ImageDraw.Draw(frame)
  draw.text((28,14),f'K1 Goalkeeper | {title}',font=bold,fill='white')
  draw.text((28,56),'Selected successful saves | CPU MuJoCo | Trained policy',font=font,fill=(174,197,221))
  for side in range(2):
   rd.qpos[:]=traces[cat*2+side][ix];mujoco.mj_forward(m,rd)
   renderer.update_scene(rd,camera=cam,scene_option=opt)
   frame.paste(Image.fromarray(renderer.render().copy()),(side*640,100))
  rendered.append(frame)
 for speed in [1,2]:
  for fi,orig in enumerate(rendered):
   frame=orig.copy();draw=ImageDraw.Draw(frame)
   draw.rectangle((0,100,1280,128),fill=(17,27,43))
   draw.text((28,101),'Left-side shot',font=font,fill='white');draw.text((668,101),'Right-side shot',font=font,fill='white')
   draw.rectangle((0,686,1280,720),fill=(17,27,43))
   draw.text((28,691),'Normal speed' if speed==1 else 'Slow-motion replay | 0.5x',font=font,fill=(174,197,221))
   for _ in range(speed):proc.stdin.write(frame.tobytes())
 proc.stdin.close()
 if proc.wait()!=0:raise RuntimeError('encoder failed')
 rendered[25].save(P/f'preview_{cat}.jpg')
 chapters.append(path);print('Rendered',path.name,flush=True)
renderer.close()
# Preserve the teammate's original single-environment clip, including normal/slow replay.
team=ROOT/'artifacts/presentation_demos_20261208/03_single_environment.mp4'
teamout=P/'04_teammate_rolling_ball.mp4'
vf="drawbox=x=0:y=0:w=iw:h=82:color=0x111b2b:t=fill,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='Rolling-ball Policy | Teammate Demo':fontcolor=white:fontsize=28:x=32:y=12,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='Teammate footage | Simulation | Normal speed then 0.5x replay':fontcolor=0xaec5dd:fontsize=18:x=32:y=50"
subprocess.run(['ffmpeg','-v','error','-y','-i',str(team),'-vf',vf,'-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p',str(teamout)],check=True)
chapters.append(teamout)
catfile=P/'chapters.txt';catfile.write_text(''.join(f"file '{f.name}'\n" for f in chapters))
final=P/'K1_successful_saves_and_team.mp4'
subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',str(catfile),'-c','copy','-movflags','+faststart',str(final)],check=True)
webm=final.with_suffix('.webm')
subprocess.run(['ffmpeg','-v','error','-y','-i',str(final),'-an','-c:v','libvpx','-deadline','realtime','-cpu-used','4','-crf','12','-b:v','3000k',str(webm)],check=True)
if __import__('shutil').which('gst-launch-1.0'):subprocess.run(['gst-launch-1.0','-q','filesrc',f'location={webm}','!','matroskademux','!','vp8dec','!','fakesink'],check=True)
print('FINAL',final,webm,flush=True)

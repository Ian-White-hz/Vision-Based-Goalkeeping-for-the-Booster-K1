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
# Preserve original six collision-free colored region panels.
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
 contact=False;goal=False;crossed=False;tilt=0;minz=10.;contact_time=None;crossing=None;goal_time=None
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
    scored=bool(abs(point[1])<.9 and .08<point[2]<1.2)
    goal |= scored
    if scored and goal_time is None:goal_time=float(d.time)
  mujoco.mj_forward(m,d)
  b=d.xpos[ballid]
  minz=min(minz,float(d.qpos[2]))
  tilt=max(tilt,float(np.degrees(np.arccos(np.clip(d.xmat[robotid].reshape(3,3)[2,2],-1,1)))))
 return np.array(frames),dict(region=region,seed=seed,robot_contact=contact,goal=goal,goal_time=goal_time,max_tilt=tilt,min_root_z=minz,crossed=crossed,crossing=crossing,contact_time=contact_time,ball_final=d.qpos[bq:bq+3].tolist(),ball_vfinal=d.qvel[bv:bv+3].tolist(),target=target[0].tolist())


if os.environ.get('K1_DEMO_USE_CACHED')=='1':
 traces=[np.load(P/f'failure_region_{i}.npz')['qpos'] for i in range(6)]
 records=json.loads((P/'provenance.json').read_text())['shots']
 assert all(t.shape==(801,m.nq) for t in traces)
 assert len(records)==6 and all(r['goal'] and r['goal_time'] is not None for r in records)
else:
 traces=[];records=[];audit=[]
 for region in range(6):
  for attempt in range(100):
   trace,rec=rollout(region,60000+region*1000+attempt)
   audit.append(rec)
   if rec['goal'] and rec['max_tilt']<30 and rec['min_root_z']>.35:
    traces.append(trace);records.append(rec)
    np.savez_compressed(P/f'failure_region_{region}.npz',qpos=trace)
    print('Selected failure',rec,flush=True)
    break
  else:raise RuntimeError(f'No confirmed goal found for region {region}')
 (P/'provenance.json').write_text(json.dumps(dict(engine='CPU MuJoCo, original training model; truth ball input',checkpoint='model_12000',selection='Selected failures; not a random evaluation sample',criterion='Ball fully crosses goal plane x=-.5 with center inside width margin abs(y)<.9 and .08<z<1.2',shots=records),indent=2))
 (P/'search_audit.json').write_text(json.dumps(audit,indent=2))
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
  draw.text((28,56),'Selected failures | Six-region goal | Ground-truth ball input',font=font,fill=(174,197,221))
  for side in range(2):
   rd.qpos[:]=traces[cat*2+side][ix];mujoco.mj_forward(m,rd)
   renderer.update_scene(rd,camera=cam,scene_option=opt)
   frame.paste(Image.fromarray(renderer.render().copy()),(side*640,100))
  rendered.append(frame)
  if fi==25:frame.save(P/f'preview_{cat}.jpg')
 for speed in [1,2]:
  for fi,orig in enumerate(rendered):
   frame=orig.copy();draw=ImageDraw.Draw(frame)
   draw.rectangle((0,100,1280,128),fill=(17,27,43))
   draw.text((28,101),'Left-side shot',font=font,fill='white');draw.text((668,101),'Right-side shot',font=font,fill='white')
   for side in range(2):
    if fi/30 >= records[cat*2+side]['goal_time']:
     draw.text((side*640+355,101),'GOAL CONCEDED',font=font,fill=(255,115,105))
   draw.rectangle((0,686,1280,720),fill=(17,27,43))
   draw.text((28,691),'Normal speed' if speed==1 else 'Slow-motion replay | 0.5x',font=font,fill=(174,197,221))
   for _ in range(speed):proc.stdin.write(frame.tobytes())
 proc.stdin.close()
 if proc.wait()!=0:raise RuntimeError('encoder failed')
 rendered[25].save(P/f'preview_{cat}.jpg')
 chapters.append(path);print('Rendered',path.name,flush=True)
renderer.close()
catfile=P/'chapters.txt';catfile.write_text(''.join(f"file '{f.name}'\n" for f in chapters))
final=P/'K1_six_regions_failures.mp4'
subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',str(catfile),'-c','copy','-movflags','+faststart',str(final)],check=True)
webm=final.with_suffix('.webm')
subprocess.run(['ffmpeg','-v','error','-y','-i',str(final),'-an','-c:v','libvpx','-deadline','realtime','-cpu-used','4','-crf','12','-b:v','3000k',str(webm)],check=True)
if __import__('shutil').which('gst-launch-1.0'):subprocess.run(['gst-launch-1.0','-q','filesrc',f'location={webm}','!','matroskademux','!','vp8dec','!','fakesink'],check=True)
print('FINAL',final,webm,flush=True)

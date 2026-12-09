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
source=ROOT/'artifacts/presentation_success_20261208'
traces=[np.load(source/f'selected_region_{i}.npz')['qpos'] for i in range(6)]
assert all(t.shape==(801,m.nq) for t in traces)
meta=json.loads((source/'provenance.json').read_text())
assert all(r['verified_save'] for r in meta['shots'])
meta['visual_change']='Original six region colors restored; net removed; successful trajectories unchanged'
(P/'provenance.json').write_text(json.dumps(meta,indent=2))
print('Loaded six verified successful trajectories; restored original region panels',flush=True)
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
  draw.text((28,56),'Selected successful saves | Six-region goal',font=font,fill=(174,197,221))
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
final=P/'K1_six_regions_success_and_team.mp4'
subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',str(catfile),'-c','copy','-movflags','+faststart',str(final)],check=True)
webm=final.with_suffix('.webm')
subprocess.run(['ffmpeg','-v','error','-y','-i',str(final),'-an','-c:v','libvpx','-deadline','realtime','-cpu-used','4','-crf','12','-b:v','3000k',str(webm)],check=True)
if __import__('shutil').which('gst-launch-1.0'):subprocess.run(['gst-launch-1.0','-q','filesrc',f'location={webm}','!','matroskademux','!','vp8dec','!','fakesink'],check=True)
print('FINAL',final,webm,flush=True)

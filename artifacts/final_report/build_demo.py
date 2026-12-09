from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess,json
P=Path(__file__).resolve().parent
(P/'tmp').mkdir(parents=True,exist_ok=True)
(P/'assets').mkdir(parents=True,exist_ok=True);ROOT=P.parents[1]
F='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';B='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
font=ImageFont.truetype(F,25);title=ImageFont.truetype(B,37)
def run(args):subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y',*args],check=True)
def card(name,heading,lines,seconds,picture=None):
 im=Image.new('RGB',(1280,720),(17,27,43));d=ImageDraw.Draw(im);d.text((48,35),heading,font=title,fill='white')
 if picture:
  img=Image.open(picture).convert('RGB');img.thumbnail((1160,495));im.paste(img,((1280-img.width)//2,115))
  y=640
 else:y=180
 for line in lines:d.text((48,y),line,font=font,fill=(190,210,229));y+=49
 path=P/'assets'/f'{name}.png';im.save(path)
 video=P/'tmp'/f'{name}.mp4'
 run(['-loop','1','-i',str(path),'-t',str(seconds),'-r','30','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-video_track_timescale','15360',str(video)])
 return video
intro=card('intro','Booster K1 | Goalkeeping in Simulation',[
 'Two independently trained skills: fast shots and rolling balls.',
 'Fast-shot training: PPO + AMP; 512 parallel environments.',
 'Input: 10-step observation history. Output: 22 joints at 50 Hz.',
 'The following fast-shot clips use ground-truth ball positions.',
 'Selected examples illustrate behavior, not an overall success rate.'
],9)
workflow=card('workflow','Visual-input workflow',['Visual pipeline evaluated separately from the ground-truth demo.'],8,ROOT/'artifacts/poster/pipeline.png')
vision=card('vision','YOLO11n | Archived synthetic validation images',['Detection boxes from the trained model; not real-camera footage.'],6,ROOT/'logs/yolo_ball/k1_head/val_batch0_pred.jpg')
fail=card('failures','Failure analysis | Six shot regions',[
 'Touching the ball is not the same as saving it.',
 'These selected examples include contact followed by a goal',
 'and shots that the robot does not touch.',
 'GOAL CONCEDED appears after the ball crosses the goal line.'
],6)
end=card('conclusion','Final results and limitations',[
 'Fast shots: 44% saved (frozen baseline: 4%).',
 'Rolling balls: 44 / 64 caught and held (69%).',
 'Separate vision test: 42% YOLO vs 43% ground-truth saves.',
 'Different test protocols; do not compare these rates directly.',
 'Simulation results only; real-robot goalkeeping is unvalidated.'
],9)
parts=[intro,workflow,vision,ROOT/'artifacts/presentation_six_regions_20261208/K1_six_regions_success_and_team.mp4',fail,ROOT/'artifacts/presentation_failures_20261208/K1_six_regions_failures.mp4',end]
cf=P/'tmp/demo_concat.txt';cf.write_text(''.join(f"file '{x}'\n" for x in parts))
run(['-f','concat','-safe','0','-i',str(cf),'-an','-vf','fps=30','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(P/'demo.mp4')])
run(['-i',str(P/'demo.mp4'),'-an','-c:v','libvpx','-deadline','realtime','-cpu-used','4','-crf','12','-b:v','2500k',str(P/'demo.webm')])
run(['-i',str(P/'demo.mp4'),'-f','null','-'])
if __import__('shutil').which('gst-launch-1.0'):subprocess.run(['gst-launch-1.0','-q','filesrc',f'location={P/"demo.webm"}','!','matroskademux','!','vp8dec','!','fakesink'],check=True)
print('Demo built and decoded successfully')

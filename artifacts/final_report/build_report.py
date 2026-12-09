from pathlib import Path
import json, shutil, html, os
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.graphics.shapes import Drawing,Rect,String,Line,Polygon
P=Path(__file__).resolve().parent; ROOT=P.parents[1]
FONT_DIR=Path(os.environ.get('TIMES_NEW_ROMAN_DIR',str(P/'assets')))
for n,f in [('TNR','times.ttf'),('TNR-Bold','timesbd.ttf'),('TNR-Italic','timesi.ttf'),('TNR-BoldItalic','timesbi.ttf')]:pdfmetrics.registerFont(TTFont(n,str(FONT_DIR/f)))
pdfmetrics.registerFontFamily('TNR',normal='TNR',bold='TNR-Bold',italic='TNR-Italic',boldItalic='TNR-BoldItalic')
body=ParagraphStyle('body',fontName='TNR',fontSize=12,leading=13.8,spaceAfter=5)
head=ParagraphStyle('head',parent=body,fontName='TNR-Bold',spaceBefore=5,spaceAfter=5)
title=ParagraphStyle('title',parent=head,fontSize=16,leading=18,alignment=TA_CENTER)
center=ParagraphStyle('center',parent=body,alignment=TA_CENTER)
caption=ParagraphStyle('caption',parent=body,fontName='TNR-Italic',spaceAfter=6)
W=468
story=[]; source=[]
def para(t,style=body):
 story.append(Paragraph(t,style));source.append(t)
def section(t):para(t,head)
def table(rows,widths):
 t=Table([[Paragraph(str(c),body) for c in r] for r in rows],colWidths=widths,hAlign='LEFT')
 t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('FONTNAME',(0,0),(-1,0),'TNR-Bold'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eaf0f6')),('LINEABOVE',(0,0),(-1,0),.7,colors.HexColor('#334155')),('LINEBELOW',(0,-1),(-1,-1),.7,colors.HexColor('#334155')),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)]))
 story.append(t);story.append(Spacer(1,5));source.append({'table':rows})
def page():story.append(PageBreak());source.append({'pagebreak':True})

def pipeline():
 d=Drawing(W,88)
 labels=[('Head RGB + depth','YOLO11n box'),('3D localization','Kalman tracking'),('10-step history','PPO actor'),('22 joint targets','PD / simulation')]
 for i,(a,b) in enumerate(labels):
  x=i*119
  d.add(Rect(x,30,110,48,fillColor=colors.HexColor('#edf3f8'),strokeColor=colors.HexColor('#385876'),strokeWidth=.7))
  d.add(String(x+55,59,a,fontName='TNR-Bold',fontSize=10.5,textAnchor='middle'))
  d.add(String(x+55,43,b,fontName='TNR',fontSize=10.5,textAnchor='middle'))
  if i<3:
   d.add(Line(x+110,54,x+118,54,strokeColor=colors.black))
   d.add(Polygon([x+118,54,x+114,57,x+114,51],fillColor=colors.black))
 d.add(String(0,11,'Training: ground-truth ball input + privileged critic + six motion priors',fontName='TNR',fontSize=11))
 return d

para('Vision-Based Goalkeeping Skills for the Booster K1',title)
para('Yan Bai, Jiahui Du, Jianghui Sun, Mingru Zhu',center)
section('1. Introduction and contributions')
para('Humanoid goalkeeping combines rapid perception, whole-body balance, and contact with a moving object. A policy must redirect a fast shot, while a slow rolling ball requires approaching, trapping, and holding. We study these complementary skills on the smaller Booster K1 in simulation. Our contributions are a K1/mjlab adaptation of Humanoid Goalkeeper, a modular head-camera ball input, a separate rolling-ball skill, and experiments separating contact, successful saves, and visual estimation error. We deliver trained policies and deployment interfaces; reliable real-robot goalkeeping is not claimed.')
section('2. Related work')
para('Humanoid Goalkeeper [1] combines region-conditioned motion priors with reinforcement learning for dynamic humanoid interception. We reuse its task and learning structure, adapting robot scale, contacts, and control to K1 rather than proposing a new RL algorithm. AMP [2] learns motion-style rewards from demonstrations without prescribing a frame-by-frame trajectory. PPO [3] supplies the policy update. Our contribution is their integration and diagnosis on K1, plus a rolling-ball controller. MuJoCo [4] and mjlab [5] provide physics and training infrastructure; YOLO11 [6] supplies a pretrained detector that we fine-tune for the ball.')
section('3. Method')
para('<b>Fast-shot control.</b> The policy uses ten 75-dimensional observations: ball position relative to the torso (3), angular velocity (3), projected gravity (3), joint-position offsets (22), joint velocities (22), and previous actions (22). A history encoder, ball estimator, and region estimator support an actor that outputs one 22-dimensional action every 20 ms. Joint targets are q<sub>default</sub> + 0.25a; PD control runs at 200 Hz. This is history-conditioned control, not a ten-action prediction horizon.')
para('Six reference-motion categories supply separate AMP discriminators trained on two-frame joint-angle transitions. Each discriminator distinguishes expert transitions (target +1) from policy transitions (target -1), with squared-error and gradient regularization. Training combines 0.6 task reward and 0.4 style reward. Rewards include reaching, ball interaction, posture, and landing. The actor is first trained with ground-truth ball position; the critic and auxiliary training labels retain privileged simulator information.')
story.append(pipeline());para('<b>Figure 1.</b> Fast-shot perception and control. Vision replaces the three ball-position inputs; it does not feed pixels directly into the actor.',caption)
page()

section('3. Method (continued)')
para('<b>Visual input.</b> A head-mounted virtual camera renders 544 × 488 RGB, depth, and segmentation. YOLO11n predicts a 2D ball box; camera projection geometry, known ball radius (0.1 m), and available depth estimate the 3D center. A ballistic Kalman filter estimates position and velocity, handles delayed measurements and brief missed detections, and transforms the estimate into the torso frame. Invalid estimates are zeroed. The perception clock is 30 Hz; the control loop is 50 Hz.')
para('We distinguish <i>truth</i>, <i>synthetic</i>, and <i>rendered</i> input. Synthetic input perturbs geometric measurements without producing images. Rendered input processes images using either segmentation-derived oracle boxes or YOLO; YOLO must be explicitly selected. Timing, depth-error, and extrinsic-noise parameters are simulation assumptions, not measured real-camera calibration.')
para('<b>Rolling-ball control.</b> A separate skill combines a PPO+AMP side-step policy that approaches a predicted interception point with a PPO catch controller that adjusts inverse-kinematics crouch, open-hand, and hold motions. A CNN segments the ball in 128 × 96 head-camera images. Training progresses through stepping/stopping, balance, low-ball control, stand-to-crouch, and the complete sequence. The fast-shot and rolling-ball skills are trained independently; no automatic selector connects them.')
section('4. Data, compute, and experimental protocol')
para('The six retargeted K1 motion clips contain 1,214 frames at 30 FPS (about 40.5 s), including flat-foot corrections. RL experience is generated online, not read from these clips. For YOLO, policy rollouts generate head-camera images and segmentation-derived box labels. Background, ball appearance, lighting, blur, and noise are randomized. Splitting by simulation environment yields 8,298 training and 622 validation images, including negative images. Both sets remain synthetic; this is not a real-image generalization test.')
table([['Training component','Configuration and measured runtime'],['Fast-shot baseline','512 environments × 100 steps/iteration; 12,000 iterations; ~15.6 h across two runs'],['PPO update','5 epochs, 4 minibatches; adaptive initial LR 0.001; discount 0.99; clip 0.2'],['YOLO11n fine-tuning','COCO initialization; 100 epochs; batch 16; image size 544; ~77 min'],['Vision-noise fine-tuning','3,000 additional iterations; ~4.38 h']], [130,338])
para('<b>Table 1.</b> Fast-shot training used an RTX 3070 Ti (8 GB VRAM) and about 614.4 million transitions. Times are log estimates. Rolling-skill training/compute logs were unavailable.',caption)
para('Fast shots begin 4.5–6 m away and reach the robot plane in 0.8–1.0 s across six regions of a 2.0 × 1.3 m goal. Evaluation uses 3,600 shots over three evaluation seeds and one training seed. Separate vision comparisons use 600 shots per input. Rolling evaluation uses 64 balls at 0.50–0.75 m/s from 3–4 m ahead with lateral offsets up to ±1.4 m.')
page()

section('5. Final results and analysis')
para('<b>Fast shots.</b> The final team evaluation reports 44% saved, versus 4% for a robot frozen in its default pose. Middle and low shots improve substantially, but high shots remain difficult (Table 2). A save means the ball stays outside the goal; contact alone does not qualify. Of arm-touched shots, only 58% stay out. Thus, motion coverage and collision quality are different objectives.')
table([['Shot category','Arm contact','Saved'],['Middle','92%','54%'],['High','37%','4%'],['Low','92%','73%'],['All categories','73%','44%']], [220,124,124])
para('<b>Table 2.</b> Final poster aggregates: 1,200 shots per height category, balanced across sides. Rounded rates; multiple evaluation seeds do not establish robustness across independently trained policies.',caption)
para('<b>Perception.</b> The same baseline achieves similar saves with truth (43%) and rendered YOLO input (42%) in the 600-shot comparison. Synthetic measurements reduce this to 36%. The one-point truth/YOLO difference is smaller than approximate binomial uncertainty (~4 percentage points per condition). Rendered depth is noiseless, so this does not establish robustness to real sensing.')
table([['Policy','Truth','Synthetic','YOLO'],['Baseline','43%','36%','42%'],['Noise-fine-tuned','36%','38%','38%']], [195,91,91,91])
para('<b>Table 3.</b> Save rates under distinct ball inputs, from the final vision comparison. Noise fine-tuning trades performance between input distributions rather than providing a uniform gain.',caption)
para('YOLO’s final training-epoch validation scores are precision 0.977, recall 0.993, mAP@50 0.979, and mAP@50–95 0.931. Reported median position error is 2–3 cm within 3 m, but approximately 35 cm beyond 4 m. Detection metrics alone therefore do not measure complete interception quality.')
para('<b>Rolling balls.</b> The team reports contact on 63/64 trials (98%) and successful capture on 44/64 (69%). Capture requires stability, remaining in bounds, no goal, and a two-hand ground hold for at least 2 s. The remaining trials comprise 13 physical failures and 7 timeouts. The 95% Wilson interval for 44/64 is approximately 57–79%; this small test and its stricter success definition preclude direct ranking against fast-shot save rates.')
para('<b>High-shot diagnosis.</b> Median high-shot height is 0.99 m, below the 1.13 m standing hand reach; reference motions reach 1.23 m. In 52% of misses, the hand never exceeds 0.90 m, implicating movement and timing. Highreach weights 20 and 100, each trained for 3,000 iterations, did not resolve this. Whether landing rewards encourage unhelpful jumps remains unproven.')
page()

section('6. Engineering challenges and deployment')
para('Porting required rescaling shot timing and regions, stabilizing elbow PD damping, correcting reference-foot posture, and matching ball contact behavior. We found that mjlab’s reported foot-contact force had the opposite sign to the upstream convention, silently disabling jump/landing reward conditions in the baseline. Correcting the sign repaired the logic but did not by itself establish a performance gain. Another mismatch is the stop-ball reward: velocity change can receive credit even when the ball subsequently enters the goal.')
para('TorchScript and ONNX actors and a ROS 2/UDP ball-input interface have been prepared. With an official K1 model, sim-to-sim standing lasted 10 s without falling (maximum tilt 8.7°). However, left-low contact dropped from 88% in training-model evaluation to 24% in deployment simulation. These are contact rates, not saves; the deployment test uses a kinematic ball. A geometric camera-pipeline check had 2.8 cm median position error, but is not a YOLO closed-loop test. An initial real-robot preparation attempt fell forward. Camera extrinsics, real-image detector adaptation, and stable physical goalkeeping remain unvalidated.')
section('7. Reproducibility and demonstration')
para('The reproducibility packet records project revision <b>1ee3383</b>, upstream reference <b>976a81f</b>, and mjlab pin <b>b517e0c</b>. The baseline is the <b>model_12000.pt</b> checkpoint in the November 17 continuation run, trained from model_6000. Saved configurations, commands, provenance, and data paths are listed in <b>REPRODUCE.txt</b>. Final aggregate rates in Tables 2–3 and rolling results are transcribed from the archived team poster [7]; new demo rollouts are not substituted for those evaluations. Complete per-trial evaluation and rolling-training logs were unavailable, limiting independent checks of sampling and early-termination handling.')
para('The accompanying <link href="demo.mp4" color="#224c77"><b>demo.mp4</b></link> shows the workflow, selected successful middle/high/low interceptions, the rolling-ball skill, and six fast-shot failure examples. Fast-shot clips are newly rendered CPU MuJoCo trajectories with the exported actor, ground-truth ball input, and six colored goal regions; they do not demonstrate YOLO control. The camera panels are visualization guides, not exact shot-sampling boundaries. The captioned sequence includes normal speed and 0.5× replay. Success examples were selected from 39 candidates, so neither the montage nor that search estimates a success rate. The original teammate rolling footage is included; no real-robot save is implied.')
section('8. Limitations and conclusions')
para('The project establishes useful K1 goalkeeping behaviors and a working simulated visual-input pipeline, while exposing a gap between touching and securing the ball. Limitations include one fast-shot training seed, synthetic-only detector data, noiseless rendered depth, incomplete rolling-skill reproducibility, and no verified real-robot goalkeeper. The skills do not cover the intermediate 0.75–4.5 m/s speed range and are not automatically selected.')
para('Possible improvements are to reward confirmed saves and useful deflection direction, shape reaching around predicted interception time, test landing-reward ablations, and introduce a high-shot curriculum. Real-camera calibration and mixed real/synthetic detector training would address perception transfer. A skill selector or unified controller could connect the two behaviors. These are proposed directions, not completed results.')
page()
section('References')
refs=[
('1','J. Ren et al.','Humanoid Goalkeeper: Learning from Position Conditioned Task-Motion Constraints.','arXiv:2510.18002, 2025.','https://arxiv.org/abs/2510.18002'),
('2','X. B. Peng, Z. Ma, P. Abbeel, S. Levine, and A. Kanazawa.','AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control.','ACM Transactions on Graphics, 2021.','https://arxiv.org/abs/2104.02180'),
('3','J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov.','Proximal Policy Optimization Algorithms.','arXiv:1707.06347, 2017.','https://arxiv.org/abs/1707.06347'),
('4','MuJoCo contributors.','MuJoCo Documentation: Overview.','Software documentation.','https://mujoco.readthedocs.io/en/stable/overview.html'),
('5','mujocolab contributors.','mjlab.','Software; project dependency pinned to b517e0c489139e7fcee95702cfb2b01931264985.','https://github.com/mujocolab/mjlab'),
('6','Ultralytics.','Ultralytics YOLO11.','Model and training documentation.','https://docs.ultralytics.com/models/yolo11/'),
('7','Y. Bai, J. Du, J. Sun, and M. Zhu.','Vision-Based Goalkeeping Skills for the Booster K1.','Project poster, December 2026; archived with this submission as team_poster.pdf.',''),
]
for n,authors,t,pub,url in refs:
 para(f'[{n}] {authors} <i>{t}</i> {pub}'+(f' <link href="{url}" color="#224c77">{url}</link>' if url else ''))

def footer(c,doc):
 c.setFont('TNR',10);c.setFillColor(colors.HexColor('#475569'))
 c.drawString(72,43,'Booster K1 Goalkeeping | Final Project Report')
 c.drawRightString(540,43,str(doc.page))

doc=SimpleDocTemplate(str(P/'Final_Project_Report.pdf'),pagesize=(612,792),rightMargin=72,leftMargin=72,topMargin=72,bottomMargin=72,title='Vision-Based Goalkeeping Skills for the Booster K1',author='Yan Bai, Jiahui Du, Jianghui Sun, Mingru Zhu')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
(P/'report_content.json').write_text(json.dumps(source,ensure_ascii=False,indent=2))
# Editable text companion, preserving tables and paper page breaks.
parts=['<!doctype html><html><head><meta charset="UTF-8"><style>@page{size:letter;margin:1in}body{font-family:"Times New Roman";font-size:12pt;line-height:1.15}p{margin:0 0 6pt}table{border-collapse:collapse;width:100%;margin:8pt 0}td{border-bottom:1px solid #ddd;padding:4pt} .pb{page-break-before:always}</style></head><body>']
for x in source:
 if isinstance(x,str):parts.append('<p>'+x.replace('<link href=','<a href=').replace('</link>','</a>')+'</p>')
 elif 'table' in x:parts.append('<table>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in r)+'</tr>' for r in x['table'])+'</table>')
 else:parts.append('<div class="pb"></div>')
parts.append('</body></html>');(P/'Final_Project_Report_editable.html').write_text('\n'.join(parts))
shutil.copyfile(ROOT/'artifacts/poster/K1_goalkeeper_poster.pdf',P/'team_poster.pdf')
print('Built',P/'Final_Project_Report.pdf')

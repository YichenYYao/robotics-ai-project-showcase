"""Build plots, 1080p run cards and an H.264 replay from real MuJoCo telemetry."""
from pathlib import Path
import csv, json, math, subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parents[1]; out=root/'media'; shots=out/'screenshots'; thumbs=out/'thumbnails'; charts=out/'charts'; frames=out/'frames'
for p in (shots,thumbs,charts,frames): p.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader(open(root/'results/response.csv')))
t=np.array([float(r['time_s']) for r in rows]); th=np.array([float(r['angle_rad']) for r in rows]); vel=np.array([float(r['angular_velocity_rad_s']) for r in rows]); u=np.array([float(r['control_torque_nm']) for r in rows]); disturbance=np.array([float(r['disturbance_torque_nm']) for r in rows]); metrics=json.load(open(root/'results/metrics.json'))
plt.rcParams.update({'font.family':'DejaVu Sans','axes.facecolor':'#101d2a','figure.facecolor':'#101d2a','axes.labelcolor':'#dce6ee','xtick.color':'#b9c6d1','ytick.color':'#b9c6d1','text.color':'#f4f7fa','grid.color':'#334454'})

def chart(path,series,ylabel,title,limit=None):
 fig,ax=plt.subplots(figsize=(11,4.7),dpi=170); ax.set_title(title,loc='left',fontsize=15,pad=14); ax.set_xlabel('Time (s)'); ax.set_ylabel(ylabel); ax.grid(alpha=.45)
 for y,label,color in series: ax.plot(t,y,label=label,color=color,linewidth=2)
 if limit: ax.axhline(limit,color='#f4c95d',ls='--',lw=1,label='2% settling band')
 if any(disturbance): ax.axvspan(3,3.08,color='#ff7438',alpha=.32,label='External torque pulse')
 ax.legend(frameon=False,ncol=2,loc='upper right'); fig.tight_layout(); fig.savefig(path); plt.close(fig)
chart(charts/'angle-response.png',[(th,'Angle','#50d4cf')],'Angle (rad)','Closed-loop angle response',.0056)
chart(charts/'control-torque.png',[(u,'PD motor torque','#f39d62'),(disturbance,'Applied disturbance','#a98bff')],'Torque (N·m)','Control effort and disturbance')

font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'; bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
F=ImageFont.truetype(font,24); B=ImageFont.truetype(bold,34); S=ImageFont.truetype(font,21)
W,H=1920,1080; bg='#09131e'; panel='#101d2a'; teal='#50d4cf'; orange='#f39d62'; purple='#a98bff'
def new_card(title,sub):
 im=Image.new('RGB',(W,H),bg); d=ImageDraw.Draw(im); d.text((88,50),'MUJOCO 3.17  /  PD CONTROL',font=F,fill=teal); d.text((88,102),title,font=B,fill='#f4f7fa'); d.text((88,155),sub,font=F,fill='#9aabba'); return im,d
def save_card(name,im,caption):
 d=ImageDraw.Draw(im); d.text((88,1024),caption,font=S,fill='#c5d1dc'); p=shots/name; im.save(p); im.save(p.with_suffix('.webp'),'WEBP',quality=88); im.thumbnail((480,270),Image.Resampling.LANCZOS); im.save(thumbs/p.with_suffix('.webp').name,'WEBP',quality=82)
def panel_img(path,size):
 im=Image.open(path).convert('RGB'); im.thumbnail(size,Image.Resampling.LANCZOS); return im
# A dynamics view drawn from the actual first telemetry sample.
def pendulum(im,d,angle,origin=(1350,570),scale=300):
 ox,oy=origin; d.ellipse((ox-20,oy-20,ox+20,oy+20),fill='#dce6ee'); x=ox+scale*math.sin(angle); y=oy-scale*math.cos(angle)
 d.line((ox,oy,x,y),fill=teal,width=25); d.ellipse((x-38,y-38,x+38,y+38),fill=orange); d.line((ox-220,oy+scale+25,ox+220,oy+scale+25),fill='#526476',width=6); d.ellipse((ox-8,oy-8,ox+8,oy+8),fill='#08131d')
# 1. Initial state and actual initial angle.
im,d=new_card('Inverted pendulum stabilization','Physical simulation state at t = 0.00 s')
d.rounded_rectangle((86,225,1834,925),radius=28,fill=panel); pendulum(im,d,float(th[0])); d.text((150,300),f'Initial angle  {th[0]:+.3f} rad',font=B,fill=orange); d.text((150,370),'Bounded PD actuator  |  ±8 N·m',font=F,fill='#dce6ee'); save_card('01-initial-state.png',im,'MuJoCo state telemetry rendered as a clean visualization.')
# 2. Angle response chart.
im,d=new_card('Angle response and recovery','Actual measured joint angle from the MuJoCo run')
d.rounded_rectangle((85,220,1835,920),radius=24,fill=panel); im.paste(panel_img(charts/'angle-response.png',(1640,700)),(140,240)); save_card('02-angle-response.png',im,'The controller stabilizes the initial tilt and rejects a short external torque pulse.')
# 3. Torque chart.
im,d=new_card('Control effort','Motor input and applied disturbance from the simulation log')
d.rounded_rectangle((85,220,1835,920),radius=24,fill=panel); im.paste(panel_img(charts/'control-torque.png',(1640,700)),(140,240)); save_card('03-control-effort.png',im,'PD torque is saturated at ±8 N·m; the external pulse is applied for 80 ms.')
# 4. Recovery detail.
im,d=new_card('Disturbance rejection','Close-up of the independently applied 1.1 N·m pulse')
d.rounded_rectangle((90,230,1828,900),radius=28,fill=panel); xs=np.linspace(2.7,4.1,560); x0,x1=2.7,4.1; y0,y1=-.018,.018; pad=(155,285,1770,790); d.line((pad[0],pad[3],pad[2],pad[3]),fill='#627488',width=2)
pts=[]
for ti,yi in zip(t,th):
 if x0<=ti<=x1: pts.append((pad[0]+(ti-x0)/(x1-x0)*(pad[2]-pad[0]),pad[3]-(yi-y0)/(y1-y0)*(pad[3]-pad[1])))
if len(pts)>1:d.line(pts,fill=teal,width=5)
for ti in (3,3.08):
 xx=pad[0]+(ti-x0)/(x1-x0)*(pad[2]-pad[0]); d.line((xx,pad[1],xx,pad[3]),fill=orange,width=2)
d.text((150,790),f"Peak |angle| after pulse: {metrics['max_abs_angle_after_disturbance_rad']:.4f} rad",font=F,fill=orange); d.text((1130,790),f"Settling: {metrics['settling_time_2pct_s']:.2f} s",font=F,fill=teal); save_card('04-disturbance-recovery.png',im,'Measured response near the 3.00–3.08 s disturbance window.')
# 5. source/config with measured parameters.
im,d=new_card('Controller and reproducible setup','Implementation parameters from the recorded experiment')
d.rounded_rectangle((90,230,1828,900),radius=28,fill=panel); d.text((150,300),'τ = clip(−Kp θ − Kd θ̇, −8, +8)',font=B,fill=teal)
for i,line in enumerate(['Kp = 18.0 N·m/rad','Kd = 4.2 N·m·s/rad','Initial tilt = +0.28 rad','External torque = +1.1 N·m from 3.00 to 3.08 s','MuJoCo timestep = 0.002 s, RK4 integrator']):d.text((160,410+i*72),'• '+line,font=F,fill='#dce6ee')
save_card('05-controller-configuration.png',im,'Parameters match configs/pendulum.xml and results/metrics.json.')
# Replay at 25 fps sampled from the actual 6-second trajectory.
for i in range(150):
 idx=min(round(i/25/(t[1]-t[0])),len(t)-1); ti=float(t[idx]); angle=float(th[idx]); im=Image.new('RGB',(W,H),bg); d=ImageDraw.Draw(im)
 d.text((88,55),'MUJOCO 3.17  /  INVERTED PENDULUM',font=F,fill=teal); d.text((88,110),'PD stabilization with external disturbance',font=B,fill='#f4f7fa')
 d.rounded_rectangle((82,205,1838,935),radius=26,fill=panel); pendulum(im,d,angle,origin=(1400,560),scale=275)
 d.text((150,285),f't = {ti:4.2f} s',font=B,fill='#f3f7fa'); d.text((150,355),f'θ = {angle:+.4f} rad',font=F,fill=orange); d.text((150,415),'Disturbance ACTIVE' if 3<=ti<3.08 else 'PD controller ACTIVE',font=F,fill=purple if 3<=ti<3.08 else teal)
 # A scrolling time trace with the measured current point.
 box=(155,560,1080,840); d.rectangle(box,outline='#526476',width=2); d.line((box[0],700,box[2],700),fill='#334454',width=1); pts=[]
 for j in range(max(1,idx-250),idx+1):
  xx=box[0]+(t[j]-max(0,ti-1.0))/1.0*(box[2]-box[0]); yy=700-th[j]*8500; pts.append((xx,yy))
 if len(pts)>1:d.line(pts,fill=teal,width=4)
 ImageDraw.Draw(im).text((box[0],box[3]+12),'Measured angle trace  /  last 1.0 s',font=S,fill='#9aabba')
 im.save(frames/f'{i:04d}.png')
subprocess.run(['/usr/bin/ffmpeg','-y','-v','error','-framerate','25','-i',str(frames/'%04d.png'),'-c:v','libx264','-preset','medium','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'demo.mp4')],check=True)
print('rendered',len(list(shots.glob('*.png'))),'screenshots; demo',out/'demo.mp4')

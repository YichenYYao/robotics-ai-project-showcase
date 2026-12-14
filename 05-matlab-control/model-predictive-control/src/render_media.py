"""Make telemetry plots and 1080p visualization from the recorded MPC simulation."""
import csv,json,subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parents[1]; media=root/'media'; shots=media/'screenshots'; thumbs=media/'thumbnails'; charts=media/'charts'; frames=media/'frames'
for d in (shots,thumbs,charts,frames): d.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader(open(root/'results/trajectory.csv'))); data={k:np.array([float(r[k]) for r in rows]) for k in rows[0]}; m=json.load(open(root/'results/metrics.json'))
t=data['time_s']; x=data['x_m']; y=data['y_m']; yr=data['reference_y_m']; ey=data['lateral_error_m']; steer=data['steering_rad']; yaw=data['yaw_rad']
plt.rcParams.update({'font.family':'DejaVu Sans','axes.facecolor':'#101d2a','figure.facecolor':'#101d2a','axes.labelcolor':'#dce6ee','xtick.color':'#b9c6d1','ytick.color':'#b9c6d1','text.color':'#f4f7fa','grid.color':'#334454'})
def makechart(path,title,xv,yv,xlabel,ylabel,color='#50d4cf',zero=False):
 fig,ax=plt.subplots(figsize=(11,4.5),dpi=170); ax.plot(xv,yv,color=color,lw=2); ax.set_title(title,loc='left',fontsize=15,pad=12);ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);ax.grid(alpha=.4)
 if zero: ax.axhline(0,color='#778899',lw=1)
 ax.axvline(7.5,color='#ff9b67',lw=1.5,ls='--',label='yaw impulse'); ax.legend(frameon=False);fig.tight_layout();fig.savefig(path);plt.close(fig)
makechart(charts/'lateral-error.png','Lateral tracking error',t,ey,'Time (s)','Error (m)',zero=True)
makechart(charts/'steering-command.png','MPC steering command',t,steer,'Time (s)','Steering (rad)',color='#f39d62',zero=True)
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf';F=ImageFont.truetype(font,24);B=ImageFont.truetype(bold,34);S=ImageFont.truetype(font,20)
W,H=1920,1080; bg='#09131e'; teal='#50d4cf'; orange='#f39d62';white='#eaf0f5';muted='#9aabba'
def make_card(title,sub):
 im=Image.new('RGB',(W,H),bg);d=ImageDraw.Draw(im);d.text((88,50),'SCIpy SLSQP  /  NONLINEAR MPC',font=F,fill=teal);d.text((88,102),title,font=B,fill=white);d.text((88,155),sub,font=F,fill=muted);return im,d
def chart_img(path,size):
 im=Image.open(path).convert('RGB'); im.thumbnail(size,Image.Resampling.LANCZOS);return im
def save(name,im,caption):
 ImageDraw.Draw(im).text((88,1020),caption,font=S,fill='#bdc9d3');p=shots/name;im.save(p);im.save(p.with_suffix('.webp'),'WEBP',quality=88);sm=im.copy();sm.thumbnail((480,270),Image.Resampling.LANCZOS);sm.save(thumbs/p.with_suffix('.webp').name,'WEBP',quality=82)
# Route visualization plotted from measured and reference coordinates.
fig,ax=plt.subplots(figsize=(11,4.8),dpi=170);ax.plot(x,yr,'--',color=orange,lw=2,label='reference');ax.plot(x,y,color=teal,lw=2,label='MPC vehicle');ax.set_aspect('equal','datalim');ax.set_xlabel('x (m)');ax.set_ylabel('y (m)');ax.set_title('Actual and reference trajectory',loc='left');ax.grid(alpha=.35);ax.legend(frameon=False);fig.tight_layout();fig.savefig(charts/'route-tracking.png');plt.close(fig)
im,d=make_card('Curved path tracking','Kinematic bicycle state and reference trajectory from the workstation run'); im.paste(chart_img(charts/'route-tracking.png',(1680,690)),(120,240)); save('01-route-overview.png',im,'The vehicle begins with lateral and heading error, then tracks the curved reference.')
for name,title,sub,path,cap in [
('02-lateral-error.png','Lateral tracking error','Measured cross-track error over the full 22-second run',charts/'lateral-error.png',f"RMS {m['rms_lateral_error_m']:.3f} m  |  Post-disturbance RMS {m['post_disturbance_rms_lateral_error_m']:.3f} m"),
('03-steering-response.png','MPC steering response','Constrained steering output selected by the receding-horizon optimizer',charts/'steering-command.png',f"Maximum absolute steering {m['max_abs_steering_rad']:.3f} rad")]:
 im,d=make_card(title,sub); im.paste(chart_img(path,(1680,690)),(120,240));save(name,im,cap)
# Disturbance close-up with reference and actual lateral offset.
im,d=make_card('Yaw disturbance recovery','A +0.30 rad yaw impulse is applied at t = 7.50 s');
fig,ax=plt.subplots(figsize=(11,4.5),dpi=170);sel=(t>=6)&(t<=13);ax.plot(t[sel],ey[sel],color=teal,lw=2);ax.axhline(0,color='#8a9aaa',lw=1);ax.axvline(7.5,color=orange,ls='--',label='yaw impulse');ax.set_xlabel('Time (s)');ax.set_ylabel('Lateral error (m)');ax.set_title('Measured error around the disturbance',loc='left');ax.grid(alpha=.4);ax.legend(frameon=False);fig.tight_layout();fig.savefig(charts/'disturbance-recovery.png');plt.close(fig)
im.paste(chart_img(charts/'disturbance-recovery.png',(1680,650)),(120,230));d=ImageDraw.Draw(im);d.text((130,905),f"Post-disturbance RMS: {m['post_disturbance_rms_lateral_error_m']:.3f} m",font=F,fill=orange);save('04-disturbance-recovery.png',im,'Measured disturbance and recovery trace, not a fabricated trajectory.')
# Config card.
im,d=make_card('Model predictive control setup','The local optimizer searches bounded future steering sequences at each control step');d.rounded_rectangle((95,235,1825,920),radius=26,fill='#101d2a'); lines=['Kinematic bicycle model, wheelbase 0.35 m','Constant forward speed 0.70 m/s; sample period 0.05 s','14-step prediction horizon, SciPy SLSQP','Steering constraint: ±0.55 rad','Objective penalizes lateral error, heading error, steering effort and changes','Simulation: 22 s with a +0.30 rad yaw impulse at 7.50 s']
for i,line in enumerate(lines): d.text((155,305+i*82),'• '+line,font=F,fill=white)
save('05-controller-configuration.png',im,'Custom nonlinear MPC implementation and measured simulation configuration.')
# Video follows the actual XY trajectory at one simulation sample per video frame.
# Time is preserved: 22 s simulation at 20 fps, 0.05 s timestep.
for i in range(len(x)):
 im=Image.new('RGB',(W,H),bg);d=ImageDraw.Draw(im);d.text((80,48),'SCIpy SLSQP  /  MPC PATH TRACKING',font=F,fill=teal);d.text((80,96),'Disturbance rejection in the kinematic bicycle simulation',font=B,fill=white)
 box=(100,190,1820,940);d.rounded_rectangle(box,radius=26,fill='#101d2a')
 xmin,xmax=float(np.min(x)-.5),float(np.max(x)+.5);ymin,ymax=float(min(y.min(),yr.min())-.7),float(max(y.max(),yr.max())+.7)
 def xy(xx,yy):return (box[0]+90+(xx-xmin)/(xmax-xmin)*(box[2]-box[0]-180),box[3]-90-(yy-ymin)/(ymax-ymin)*(box[3]-box[1]-180))
 refpts=[xy(a,b) for a,b in zip(x,yr)];actpts=[xy(a,b) for a,b in zip(x[:i+1],y[:i+1])]
 d.line(refpts,fill='#d38e5f',width=3);d.line(actpts,fill=teal,width=6)
 px,py=xy(x[i],y[i]);d.ellipse((px-18,py-18,px+18,py+18),fill='#f1f4f7',outline=teal,width=5)
 ti=float(t[i]); status='YAW IMPULSE' if 7.5<=ti<8.0 else 'MPC TRACKING';d.text((130,220),f't = {ti:05.2f} s',font=B,fill=white);d.text((130,278),status,font=F,fill=orange if status=='YAW IMPULSE' else teal)
 d.text((130,345),f'lateral error {ey[i]:+.3f} m',font=F,fill=white);im.save(frames/f'{i:04d}.png')
subprocess.run(['/usr/bin/ffmpeg','-y','-v','error','-framerate','20','-i',str(frames/'%04d.png'),'-c:v','libx264','-preset','medium','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(media/'demo.mp4')],check=True)
print(f'Wrote {len(list(shots.glob("*.png")))} screenshot PNGs and 22-second H.264 demo.')

"""Run and visualize a two-link planar arm's nonlinear torque dynamics."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from PIL import Image

# SI units; angles in radians, positive counter-clockwise in the vertical X-Z plane.
P={'L1_m':0.45,'L2_m':0.36,'m1_kg':1.20,'m2_kg':0.80,'g_mps2':9.81,
   'viscous_friction_Nms_per_rad':[0.05,0.03],'torque_limit_Nm':8.0,
   'kp_Nm_per_rad':[45.0,32.0],'kd_Nms_per_rad':[12.0,8.0],
   'disturbance_start_s':4.5,'disturbance_end_s':4.7,'disturbance_torque_Nm':[0.8,-0.5]}
P['r1_m']=P['L1_m']/2; P['r2_m']=P['L2_m']/2
P['I1_kgm2']=P['m1_kg']*P['L1_m']**2/12; P['I2_kgm2']=P['m2_kg']*P['L2_m']**2/12

def ref(t):
 q=np.array([0.35+0.30*np.sin(.65*t),1.0+0.25*np.sin(.90*t+.30)])
 qd=np.array([.30*.65*np.cos(.65*t),.25*.90*np.cos(.90*t+.30)])
 qdd=np.array([-.30*.65**2*np.sin(.65*t),-.25*.90**2*np.sin(.90*t+.30)])
 return q,qd,qdd

def terms(q,qd):
 l1,l2,m1,m2,r1,r2,I1,I2,g=[P[k] for k in ('L1_m','L2_m','m1_kg','m2_kg','r1_m','r2_m','I1_kgm2','I2_kgm2','g_mps2')]
 c2=np.cos(q[1]);s2=np.sin(q[1])
 M=np.array([[I1+I2+m1*r1*r1+m2*(l1*l1+r2*r2+2*l1*r2*c2),I2+m2*(r2*r2+l1*r2*c2)],
             [I2+m2*(r2*r2+l1*r2*c2),I2+m2*r2*r2]])
 h=-m2*l1*r2*s2
 C=np.array([h*(2*qd[0]*qd[1]+qd[1]**2),-h*qd[0]**2])
 G=np.array([(m1*r1+m2*l1)*g*np.cos(q[0])+m2*r2*g*np.cos(q[0]+q[1]),m2*r2*g*np.cos(q[0]+q[1])])
 B=np.array(P['viscous_friction_Nms_per_rad'])*qd
 return M,C,G,B

def disturbance(t):
 return np.array(P['disturbance_torque_Nm']) if P['disturbance_start_s']<=t<P['disturbance_end_s'] else np.zeros(2)

def control(t,q,qd):
 qr,qdr,qddr=ref(t);M,C,G,B=terms(q,qd)
 cmd=qddr+np.array(P['kp_Nm_per_rad'])*(qr-q)+np.array(P['kd_Nms_per_rad'])*(qdr-qd)
 return np.clip(M@cmd+C+G+B,-P['torque_limit_Nm'],P['torque_limit_Nm'])

def rhs(t,y):
 q,qd=y[:2],y[2:];M,C,G,B=terms(q,qd);tau=control(t,q,qd)
 qdd=np.linalg.solve(M,tau+disturbance(t)-C-G-B)
 return np.r_[qd,qdd]

def fk(q):
 x=P['L1_m']*np.cos(q[0])+P['L2_m']*np.cos(q.sum())
 z=P['L1_m']*np.sin(q[0])+P['L2_m']*np.sin(q.sum())
 return np.array([x,z])

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--media',type=Path,required=True);ap.add_argument('--duration',type=float,default=10.0);ap.add_argument('--rate',type=float,default=100.0);a=ap.parse_args()
 a.output.mkdir(parents=True,exist_ok=False); a.media.mkdir(parents=True,exist_ok=True); shots=a.media/'screenshots'; charts=a.media/'charts'; thumbs=shots/'thumbnails'; thumbs.mkdir(parents=True,exist_ok=True);charts.mkdir(parents=True,exist_ok=True)
 dt=1/a.rate;t=np.arange(0,a.duration+dt/2,dt);y0=np.array([-.35,.25,0.,0.])
 sol=solve_ivp(rhs,(0,a.duration),y0,t_eval=t,method='DOP853',rtol=1e-9,atol=1e-11,max_step=dt)
 if not sol.success:raise RuntimeError(sol.message)
 q=sol.y[:2].T;qd=sol.y[2:].T;qr=np.array([ref(x)[0] for x in t]);qdr=np.array([ref(x)[1] for x in t]);qddr=np.array([ref(x)[2] for x in t]);tau=np.array([control(x,qq,vv) for x,qq,vv in zip(t,q,qd)])
 ee=np.array([fk(x) for x in q]);ee_ref=np.array([fk(x) for x in qr]);ee_err=np.linalg.norm(ee-ee_ref,axis=1);err=q-qr
 with (a.output/'trajectory.csv').open('x',newline='') as f:
  w=csv.writer(f);w.writerow(['time_s','q1_rad','q2_rad','q1_ref_rad','q2_ref_rad','qd1_radps','qd2_radps','qd1_ref_radps','qd2_ref_radps','qdd1_radps2','qdd2_radps2','tau1_Nm','tau2_Nm','x_ee_m','z_ee_m','x_ref_m','z_ref_m','ee_error_m','q1_error_rad','q2_error_rad','disturbance_tau1_Nm','disturbance_tau2_Nm'])
  for i,x in enumerate(t):w.writerow([x,*q[i],*qr[i],*qd[i],*qdr[i],*rhs(x,np.r_[q[i],qd[i]])[2:],*tau[i],*ee[i],*ee_ref[i],ee_err[i],*err[i],*disturbance(x)])
 rms=float(np.sqrt(np.mean(err[t>=1]**2))); ee_rms=float(np.sqrt(np.mean(ee_err[t>=1]**2)))
 metrics={'model':'planar 2R rigid links; point-free uniform rods; no contact or payload','duration_s':float(a.duration),'sample_rate_hz':float(a.rate),'samples':len(t),'solver':'SciPy solve_ivp DOP853','rtol':1e-9,'atol':1e-11,'initial_q_rad':y0[:2].tolist(),'joint_rms_tracking_error_rad_after_1s':rms,'end_effector_rms_tracking_error_m_after_1s':ee_rms,'max_abs_torque_Nm':float(np.max(np.abs(tau))),'torque_saturation_fraction':float(np.mean(np.abs(tau)>=P['torque_limit_Nm']-1e-9)),'disturbance_window_s':[P['disturbance_start_s'],P['disturbance_end_s']],'end_effector_final_error_m':float(ee_err[-1]),'coordinate_frame':'vertical X-Z plane; +X right, +Z up; joint angles CCW from +X','rotation_representation':'planar scalar joint angles in rad'}
 (a.output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');(a.output/'arm-model.json').write_text(json.dumps({'parameters':P,'state_order':['q1_rad','q2_rad','qd1_radps','qd2_radps'],'input_order':['tau1_Nm','tau2_Nm'],'dynamics':'M(q) qdd + C(q,qd) + G(q) + B qd = tau + tau_disturbance'},indent=2)+'\n')
 plt.rcParams.update({'font.size':11,'axes.titlesize':16,'figure.facecolor':'#f6f8fb','axes.facecolor':'white','axes.grid':True,'grid.alpha':.26})
 def save(fig,name):
  png=shots/name;fig.savefig(png,dpi=150,bbox_inches='tight');plt.close(fig);im=Image.open(png).convert('RGB').resize((1920,1080),Image.Resampling.LANCZOS);im.save(png,optimize=True);im.save(png.with_suffix('.webp'),format='WEBP',quality=88,method=6);im.resize((480,270),Image.Resampling.LANCZOS).save(thumbs/png.with_suffix('.webp').name,format='WEBP',quality=82)
 # overview/configuration screenshot: dimensions, nominal joint limits not claimed.
 fig,ax=plt.subplots(figsize=(12.8,7.2));
 for idx,tt in enumerate([0.,2.,4.5,7.,10.]):
  qi=q[np.argmin(abs(t-tt))];base=np.array([0.,0.]);el=base+P['L1_m']*np.array([np.cos(qi[0]),np.sin(qi[0])]);tip=el+P['L2_m']*np.array([np.cos(qi.sum()),np.sin(qi.sum())]);ax.plot([base[0],el[0],tip[0]],[base[1],el[1],tip[1]],'-o',lw=3,ms=7,alpha=.38+.12*idx,label=f't={tt:g}s')
 ax.set(xlim=(-.55,.95),ylim=(-.65,.85),xlabel='X (m)',ylabel='Z (m)',title='Two-Link Arm Configuration During Dynamics Run');ax.set_aspect('equal');ax.legend(ncol=5,loc='upper right');save(fig,'01-arm-configuration.png')
 fig,axs=plt.subplots(2,1,figsize=(12.8,7.2),sharex=True)
 for i in range(2):axs[i].plot(t,q[:,i],label=f'q{i+1} actual');axs[i].plot(t,qr[:,i],'--',label=f'q{i+1} reference');axs[i].set_ylabel('angle (rad)');axs[i].legend(ncol=2)
 axs[0].set_title('Joint Angle Tracking');axs[-1].set_xlabel('time (s)');save(fig,'02-joint-angle-tracking.png')
 fig,axs=plt.subplots(2,1,figsize=(12.8,7.2),sharex=True)
 for i in range(2):axs[i].plot(t,qd[:,i],label=f'qd{i+1} actual');axs[i].plot(t,qdr[:,i],'--',label=f'qd{i+1} reference');axs[i].set_ylabel('rad/s');axs[i].legend(ncol=2)
 axs[0].set_title('Joint Velocity Response');axs[-1].set_xlabel('time (s)');save(fig,'03-joint-velocity-response.png')
 fig,ax=plt.subplots(figsize=(12.8,7.2));ax.plot(t,tau[:,0],label='joint 1 torque');ax.plot(t,tau[:,1],label='joint 2 torque');ax.axvspan(P['disturbance_start_s'],P['disturbance_end_s'],color='#d9534f',alpha=.15,label='external torque pulse');ax.axhline(P['torque_limit_Nm'],ls=':',c='black');ax.axhline(-P['torque_limit_Nm'],ls=':',c='black');ax.set(title='Actuator Torque and Disturbance',xlabel='time (s)',ylabel='torque (N·m)');ax.legend(ncol=3);save(fig,'04-joint-torque-disturbance.png')
 fig,ax=plt.subplots(figsize=(12.8,7.2));ax.plot(ee_ref[:,0],ee_ref[:,1],'--',lw=2,label='reference end-effector path');ax.plot(ee[:,0],ee[:,1],lw=1.7,label='simulated path');ax.scatter(*ee[0],c='green',label='start');ax.scatter(*ee[-1],c='red',label='end');ax.set(title='End-Effector Path in X-Z Plane',xlabel='X (m)',ylabel='Z (m)');ax.set_aspect('equal');ax.legend();save(fig,'05-end-effector-path.png')
 fig,ax=plt.subplots(figsize=(12.8,7.2));ax.axis('off');formula=r'$M(q)\ddot q + C(q,\dot q)+G(q)+B\dot q=\tau+\tau_d$';ax.text(.5,.82,'Planar 2R Rigid-Body Dynamics',ha='center',fontsize=22);ax.text(.5,.62,formula,ha='center',fontsize=26);param='L1=0.45 m   L2=0.36 m   m1=1.20 kg   m2=0.80 kg   g=9.81 m/s²\\nPPO not used — deterministic computed-torque tracking + viscous friction';ax.text(.5,.39,param,ha='center',va='center',fontsize=15);ax.text(.5,.15,f'RMS joint error after 1 s: {rms:.4f} rad    End-effector RMS: {ee_rms:.4f} m',ha='center',fontsize=15);save(fig,'06-dynamics-model-and-metrics.png')
 # Keep one chart copy for direct website chart discovery.
 for f in sorted(shots.glob('0[2-6]-*.png')):
  im=Image.open(f).convert('RGB');im.save(charts/f.name,format='PNG',optimize=True);im.save(charts/f.with_suffix('.webp'),format='WEBP',quality=88)
 # Animate the actual integrated trajectory; every video frame corresponds to 0.05 simulated seconds.
 fig=plt.figure(figsize=(12.8,7.2),dpi=150);gs=fig.add_gridspec(2,2,width_ratios=[1.05,1.4]);arm=fig.add_subplot(gs[:,0]);ang=fig.add_subplot(gs[0,1]);tor=fig.add_subplot(gs[1,1]);arm.set(xlim=(-.5,.95),ylim=(-.55,.85),xlabel='X (m)',ylabel='Z (m)',title='Simulated 2R Arm');arm.set_aspect('equal');arm.grid(True,alpha=.25);line,=arm.plot([],[],'o-',lw=6,ms=10,color='#2266a8');ang.plot(t,q[:,0],label='q1');ang.plot(t,q[:,1],label='q2');ang.plot(t,qr[:,0],'--',color='#2266a8',alpha=.45);ang.plot(t,qr[:,1],'--',color='#ff7f0e',alpha=.45);cursor=ang.axvline(0,color='black',lw=1);ang.set(title='Joint Angles (rad)',xlabel='time (s)',ylabel='rad');ang.legend(ncol=2);tor.plot(t,tau[:,0],label='tau1');tor.plot(t,tau[:,1],label='tau2');tc=tor.axvline(0,color='black',lw=1);tor.axvspan(P['disturbance_start_s'],P['disturbance_end_s'],color='red',alpha=.12);tor.set(title='Actuator Torque (N·m)',xlabel='time (s)',ylabel='N·m');tor.legend(ncol=2);fig.suptitle('Planar 2R Arm Dynamics — SciPy DOP853; real-time playback')
 frame_ids=np.arange(0,len(t),3);frame_ids=np.unique(np.r_[frame_ids,len(t)-1])
 def animate(k):
  i=frame_ids[k];e=np.array([P['L1_m']*np.cos(q[i,0]),P['L1_m']*np.sin(q[i,0])]);p2=e+P['L2_m']*np.array([np.cos(q[i].sum()),np.sin(q[i].sum())]);line.set_data([0,e[0],p2[0]],[0,e[1],p2[1]]);cursor.set_xdata([t[i],t[i]]);tc.set_xdata([t[i],t[i]]);return line,cursor,tc
 anim=FuncAnimation(fig,animate,frames=len(frame_ids),interval=33,blit=True);anim.save(a.media/'demo.mp4',writer=FFMpegWriter(fps=30,codec='libx264',bitrate=4500,extra_args=['-pix_fmt','yuv420p','-movflags','+faststart']));plt.close(fig)
 cover=Image.open(shots/'01-arm-configuration.webp');cover.save(a.media/'cover.webp')
 print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()

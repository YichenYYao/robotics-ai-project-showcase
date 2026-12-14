#!/usr/bin/env python3
"""Render verified MoveIt trajectory states and chart exports from recorded joint values."""
import argparse,json,xml.etree.ElementTree as ET,subprocess
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.spatial.transform import Rotation
from PIL import Image
import imageio_ffmpeg

DARK='#101820'; GRID='#2b3b47'; CYAN='#61dafb'; ORANGE='#ffb45b'; WHITE='#edf3f7'
def load_chain(urdf):
 root=ET.parse(urdf).getroot(); by_parent={}
 for j in root.findall('joint'): by_parent[j.find('parent').get('link')]=j
 chain=[]; link='panda_link0'
 while link!='panda_link8':
  j=by_parent[link]; ori=j.find('origin'); xyz=np.zeros(3);rpy=np.zeros(3)
  if ori is not None:
   xyz=np.fromstring(ori.get('xyz','0 0 0'),sep=' '); rpy=np.fromstring(ori.get('rpy','0 0 0'),sep=' ')
  axis=np.fromstring(j.find('axis').get('xyz'),sep=' ') if j.find('axis') is not None else np.array([0.,0.,1.])
  chain.append((j.get('name'),j.get('type'),xyz,rpy,axis,link,j.find('child').get('link'))); link=j.find('child').get('link')
 return chain

def fk(chain,names,values):
 q=dict(zip(names,values)); T=np.eye(4); pts=[T[:3,3].copy()]
 for n,kind,xyz,rpy,axis,parent,child in chain:
  O=np.eye(4);O[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix();O[:3,3]=xyz;T=T@O
  if kind in ('revolute','continuous'):
   R=np.eye(4);R[:3,:3]=Rotation.from_rotvec(axis*q[n]).as_matrix();T=T@R
  pts.append(T[:3,3].copy())
 return np.asarray(pts)

def draw_state(ax,pts,target):
 ax.plot(pts[:,0],pts[:,1],pts[:,2],'-o',color=CYAN,lw=6,ms=10,mec=WHITE,mew=1.4)
 ax.scatter(*pts[-1],s=150,color=ORANGE,marker='o',edgecolors='white',linewidths=1.2,label='Panda link 8')
 ax.scatter(*target,s=160,color='#ff5964',marker='x',linewidths=4,label='Target')
 ax.plot([0,0],[0,0],[0,.16],color='#b7c7d4',lw=2)
 ax.set(xlim=(-.15,.78),ylim=(-.68,.68),zlim=(0,.95),xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)')
 ax.set_box_aspect((.93,1.36,.95));ax.view_init(elev=24,azim=-55)
 ax.set_facecolor(DARK);ax.tick_params(colors=WHITE,labelsize=9)
 for axis in (ax.xaxis,ax.yaxis,ax.zaxis): axis.pane.set_facecolor((.06,.09,.12,1));axis.pane.set_edgecolor(GRID);axis._axinfo['grid']['color']=GRID

def make_frame(path, rows, times, target, i, chain, names, frame_path=None):
 q=rows[i];pts=fk(chain,names,q); t=times[i]
 fig=plt.figure(figsize=(19.2,10.8),dpi=100,facecolor=DARK); gs=GridSpec(1,2,width_ratios=[1.12,1.0],wspace=.12,left=.04,right=.98,top=.90,bottom=.10)
 ax=fig.add_subplot(gs[0,0],projection='3d');draw_state(ax,pts,target);ax.legend(loc='upper left',facecolor=DARK,labelcolor=WHITE)
 ax2=fig.add_subplot(gs[0,1]);ax2.set_facecolor(DARK);colors=['#61dafb','#ffb45b','#a6e3a1','#f38ba8','#cba6f7','#89b4fa','#f9e2af']
 for j,n in enumerate(names): ax2.plot(times,rows[:,j],lw=1.8,color=colors[j],label=n.replace('panda_joint','J'))
 ax2.axvline(t,color=ORANGE,lw=2,ls='--');ax2.set_xlabel('Trajectory time (s)',color=WHITE);ax2.set_ylabel('Joint position (rad)',color=WHITE);ax2.tick_params(colors=WHITE);ax2.grid(color=GRID,alpha=.7);ax2.legend(ncol=2,fontsize=8,facecolor=DARK,labelcolor=WHITE,loc='upper left')
 err=float(np.linalg.norm(pts[-1]-target));fig.suptitle('MOVEIT2 PANDA · PLANNED AND EXECUTED MOCK-CONTROLLER TRAJECTORY',color=WHITE,fontsize=19,fontweight='bold',x=.05,ha='left')
 fig.text(.05,.035,f't = {t:.2f} s  |  panda_link8 = [{pts[-1,0]:.3f}, {pts[-1,1]:.3f}, {pts[-1,2]:.3f}] m  |  target error = {err*1000:.1f} mm  |  7-DOF trajectory',color='#b7c7d4',fontsize=11)
 if frame_path: fig.savefig(frame_path,facecolor=DARK);plt.close(fig)
 return fig

def main():
 p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--media-dir',type=Path,required=True);p.add_argument('--urdf',type=Path,default=Path('/opt/ros/jazzy/share/moveit_resources_panda_description/urdf/panda.urdf'));a=p.parse_args();a.media_dir.mkdir(parents=True,exist_ok=False); (a.media_dir/'screenshots').mkdir()
 d=json.load(open(a.run_dir/'results/result.json'));names=d['trajectory_joint_names'];rows=np.asarray([r['positions_rad'] for r in d['trajectory']]);times=np.asarray([r['time_s'] for r in d['trajectory']]);target=np.asarray(d['target_pose_m_rad']['position_xyz_m']);chain=load_chain(a.urdf)
 for name,i in [('01-start-state',0),('02-arm-motion-early',12),('03-arm-motion-midpoint',26),('04-arm-motion-late',40),('05-target-pose',len(rows)-1)]:
  fig=make_frame(None,rows,times,target,i,chain,names); fig.savefig(a.media_dir/'screenshots'/f'{name}.png' if (a.media_dir/'screenshots').exists() else a.media_dir/f'{name}.png',facecolor=DARK);plt.close(fig)
 # charts from the actual planned/commanded trajectory
 charts=a.media_dir/'charts';charts.mkdir()
 plt.figure(figsize=(14,7),facecolor=DARK);ax=plt.gca();ax.set_facecolor(DARK)
 for j,n in enumerate(names):ax.plot(times,rows[:,j],label=n,color=['#61dafb','#ffb45b','#a6e3a1','#f38ba8','#cba6f7','#89b4fa','#f9e2af'][j])
 ax.set(title='Panda Joint Position Trajectory',xlabel='Time (s)',ylabel='Joint position (rad)');ax.tick_params(colors=WHITE);ax.xaxis.label.set_color(WHITE);ax.yaxis.label.set_color(WHITE);ax.title.set_color(WHITE);ax.grid(color=GRID);ax.legend(ncol=2,facecolor=DARK,labelcolor=WHITE);plt.tight_layout();plt.savefig(charts/'06-joint-position.png',dpi=150,facecolor=DARK);plt.close()
 vel=np.gradient(rows,times,axis=0)
 plt.figure(figsize=(14,7),facecolor=DARK);ax=plt.gca();ax.set_facecolor(DARK)
 for j,n in enumerate(names):ax.plot(times,vel[:,j],label=n,color=['#61dafb','#ffb45b','#a6e3a1','#f38ba8','#cba6f7','#89b4fa','#f9e2af'][j])
 ax.set(title='Panda Joint Velocity (derived from recorded trajectory positions)',xlabel='Time (s)',ylabel='Joint velocity (rad/s)');ax.tick_params(colors=WHITE);ax.xaxis.label.set_color(WHITE);ax.yaxis.label.set_color(WHITE);ax.title.set_color(WHITE);ax.grid(color=GRID);ax.legend(ncol=2,facecolor=DARK,labelcolor=WHITE);plt.tight_layout();plt.savefig(charts/'07-joint-velocity.png',dpi=150,facecolor=DARK);plt.close()
 pts=np.asarray([fk(chain,names,q) for q in rows]);end=pts[:,-1,:]
 import csv
 with (a.run_dir/'results/end-effector-trajectory.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['time_s','x_m','y_m','z_m']);w.writerows([[times[k],*end[k]] for k in range(len(times))])
 (a.run_dir/'results/end-effector-trajectory.json').write_text(json.dumps({'source':'MoveIt2 returned joint trajectory plus Panda URDF forward kinematics','coordinate_frame':'panda_link0','length_unit':'m','angle_unit':'rad','time_unit':'s','link':'panda_link8','samples':[{'time_s':float(times[k]),'position_xyz_m':end[k].tolist()} for k in range(len(times))]},indent=2)+'\n')
 fig=plt.figure(figsize=(12,8),facecolor=DARK);ax=fig.add_subplot(111,projection='3d');draw_state(ax,pts[-1],target);ax.plot(end[:,0],end[:,1],end[:,2],color=ORANGE,lw=3,label='FK of MoveIt trajectory');ax.legend(facecolor=DARK,labelcolor=WHITE);plt.title('End-effector Path Reconstructed from Recorded Joints',color=WHITE);plt.tight_layout();plt.savefig(charts/'08-end-effector-path.png',dpi=150,facecolor=DARK);plt.close()
 err=float(np.linalg.norm(end[-1]-target));d['fk_validation']={'urdf':'/opt/ros/jazzy/share/moveit_resources_panda_description/urdf/panda.urdf','link':'panda_link8','final_xyz_m':end[-1].tolist(),'target_error_m':err,'target_tolerance_radius_m':.015,'passed':err<=.015,'method':'Forward kinematics from the installed official Panda URDF and returned MoveIt joint trajectory'};json.dump(d,open(a.run_dir/'results/result.json','w'),indent=2);open(a.run_dir/'results/result.json','a').write('\n')
 if err>.015:raise SystemExit(f'FK target error {err:.4f}m exceeds 15 mm')
 # 53 frames of kinematic replay, slowed to a 15.9 s web demo.
 fr=a.media_dir/'frames';fr.mkdir()
 for i in range(len(rows)):
  fig=make_frame(None,rows,times,target,i,chain,names);fig.savefig(fr/f'frame_{i:04d}.png',facecolor=DARK);plt.close(fig)
 ff=imageio_ffmpeg.get_ffmpeg_exe();out=a.media_dir/'demo.mp4'
 subprocess.run([ff,'-hide_banner','-loglevel','error','-y','-framerate','10','-i',str(fr/'frame_%04d.png'),'-vf','setpts=3*PTS,fps=30','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)
 Image.open(a.media_dir/'screenshots/05-target-pose.png').convert('RGB').save(a.media_dir/'cover.webp','WEBP',quality=88)
 thumbs=a.media_dir/'thumbnails';thumbs.mkdir()
 for f in sorted((a.media_dir/'screenshots').glob('0*.png')):
  im=Image.open(f).convert('RGB'); im.save(a.media_dir/(f.stem+'.webp'),'WEBP',quality=86); im.thumbnail((480,270));im.save(thumbs/(f.stem+'.webp'),'WEBP',quality=82)
 caps={'screenshots':[{'file':f,'caption':f'Kinematic Panda arm and synchronized joint trajectory at {times[i]:.2f} s, reconstructed from the actual MoveIt2 returned joint trajectory and the installed Panda URDF.'} for f,i in [('01-start-state.png',0),('02-arm-motion-early.png',12),('03-arm-motion-midpoint.png',26),('04-arm-motion-late.png',40),('05-target-pose.png',len(rows)-1)]]}
 (a.media_dir/'captions.json').write_text(json.dumps(caps,indent=2)+'\n');print(json.dumps({'fk_validation':d['fk_validation'],'screenshots':5,'charts':3,'video':str(out)},indent=2))
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Create website media from an actual saved Gazebo/SLAM run."""
import argparse,csv,json,subprocess
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image
import imageio_ffmpeg
DARK='#101820';GRID='#2b3b47';CYAN='#61dafb';ORANGE='#ffb45b';WHITE='#edf3f7'
def read_csv(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def map_data(npz):
 a=np.load(npz);g=a['grid'];m=json.loads(str(a['metadata']));return g,m,float(a['stamp_s'])
def draw_grid(ax,g,m):
 ox,oy,_=m['origin_m'];res=m['resolution_m'];h,w=g.shape
 arr=np.where(g<0,0,np.where(g>=50,2,1))
 ax.set_facecolor(DARK);ax.tick_params(colors=WHITE)
 ax.imshow(arr,origin='lower',extent=[ox,ox+w*res,oy,oy+h*res],interpolation='nearest',cmap=ListedColormap(['#656d75','#f3f6f8','#18232c']),vmin=0,vmax=2)
 ax.set(xlabel='Map x (m)',ylabel='Map y (m)');ax.tick_params(colors=WHITE);ax.xaxis.label.set_color(WHITE);ax.yaxis.label.set_color(WHITE);ax.grid(color=GRID,alpha=.3)
def style(fig,ax,title,subtitle):
 fig.patch.set_facecolor(DARK);ax.set_facecolor(DARK);ax.set_title(title,color=WHITE,fontsize=20,fontweight='bold',loc='left',pad=14);fig.text(.04,.025,subtitle,color='#b7c7d4',fontsize=10)
def frame_map(out,g,m,stamp,odom,mask):
 fig,axs=plt.subplots(1,2,figsize=(19.2,10.8),dpi=100);draw_grid(axs[0],g,m);draw_grid(axs[1],g,m)
 axs[0].set_title('Occupancy grid · map frame',color=WHITE,loc='left');axs[1].set_title('Robot odometry · odom frame',color=WHITE,loc='left')
 if mask.any():
  x=np.array([float(r['x_m']) for r in odom])[mask];y=np.array([float(r['y_m']) for r in odom])[mask]
  axs[1].set_facecolor(DARK);axs[1].tick_params(colors=WHITE);axs[1].xaxis.label.set_color(WHITE);axs[1].yaxis.label.set_color(WHITE);axs[1].set_facecolor(DARK);axs[1].tick_params(colors=WHITE);axs[1].xaxis.label.set_color(WHITE);axs[1].yaxis.label.set_color(WHITE);axs[1].plot(x,y,color=CYAN,lw=2);axs[1].scatter(x[0],y[0],color='#a6e3a1',s=60,label='Start');axs[1].scatter(x[-1],y[-1],color=ORANGE,s=60,label='Current');axs[1].legend(facecolor=DARK,labelcolor=WHITE)
 axs[0].text(.03,.96,f'SLAM snapshot t={stamp:.1f} s',transform=axs[0].transAxes,color=WHITE,va='top',bbox={'facecolor':DARK,'alpha':.8,'edgecolor':GRID})
 style(fig,axs[0],'','')
 fig.suptitle('TURTLEBOT3 SLAM · REAL GAZEBO / SLAM_TOOLBOX OUTPUT',color=WHITE,fontsize=20,fontweight='bold',x=.04,ha='left',y=.98)
 fig.text(.04,.015,f'map {m["width"] if "width" in m else g.shape[1]} × {g.shape[0]} cells · resolution {m["resolution_m"]:.3f} m/cell · saved OccupancyGrid snapshot',color='#b7c7d4')
 fig.savefig(out,facecolor=DARK);plt.close(fig)
def main():
 p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--media-dir',type=Path,required=True);a=p.parse_args();out=a.run_dir/'results';a.media_dir.mkdir(parents=True,exist_ok=False);ss=a.media_dir/'screenshots';ss.mkdir();ch=a.media_dir/'charts';ch.mkdir();fr=a.media_dir/'frames';fr.mkdir()
 metrics=json.load(open(out/'metrics.json'));odom=read_csv(out/'odometry.csv');cmd=read_csv(out/'commands.csv');scan=json.load(open(out/'laser_scans.json'))['samples'];npz=sorted((out/'map_snapshots').glob('*.npz'));maps=[map_data(x) for x in npz];g,m,stamp=maps[-1]
 # 1 final map and path; odom frame remains separately labeled because map->odom is a distinct TF.
 fig,axs=plt.subplots(1,2,figsize=(19.2,10.8),dpi=100);draw_grid(axs[0],g,m);axs[0].set_title('Final SLAM occupancy map · map frame',color=WHITE,loc='left')
 x=np.array([float(r['x_m']) for r in odom]);y=np.array([float(r['y_m']) for r in odom]);tt=np.array([float(r['stamp_s']) for r in odom]);axs[1].set_facecolor(DARK);axs[1].tick_params(colors=WHITE);axs[1].xaxis.label.set_color(WHITE);axs[1].yaxis.label.set_color(WHITE);axs[1].set_facecolor(DARK);axs[1].tick_params(colors=WHITE);axs[1].xaxis.label.set_color(WHITE);axs[1].yaxis.label.set_color(WHITE);axs[1].plot(x,y,color=CYAN,lw=2);axs[1].scatter(x[0],y[0],color='#a6e3a1',s=70,label='Start');axs[1].scatter(x[-1],y[-1],color=ORANGE,s=70,label='End');axs[1].set_aspect('equal');axs[1].set(xlabel='Odometry x (m)',ylabel='Odometry y (m)');axs[1].set_title('Measured odometry path · odom frame',color=WHITE,loc='left');axs[1].legend(facecolor=DARK,labelcolor=WHITE);style(fig,axs[0],'','');fig.suptitle('TURTLEBOT3 SLAM · FINAL MAP AND MEASURED PATH',color=WHITE,fontsize=20,fontweight='bold',x=.04,ha='left',y=.98);fig.text(.04,.02,f'{metrics["laser_scan_samples"]} LaserScan samples · {metrics["odometry_samples"]} odometry points · path length {metrics["path_length_m"]:.2f} m · grid {g.shape[1]}×{g.shape[0]} @ {m["resolution_m"]:.2f} m/cell',color='#b7c7d4');fig.savefig(ss/'01-final-map-and-odometry.png',facecolor=DARK);plt.close(fig)
 # 2 xy/time trajectory
 fig,ax=plt.subplots(figsize=(19.2,10.8),dpi=100);pts=ax.scatter(x,y,c=tt,cmap='viridis',s=12);ax.plot(x,y,color=CYAN,alpha=.45,lw=1);ax.scatter(x[0],y[0],color='#a6e3a1',s=100,label='Start');ax.scatter(x[-1],y[-1],color=ORANGE,s=100,label='End');ax.set_aspect('equal');ax.set(xlabel='x (m)',ylabel='y (m)');ax.legend(facecolor=DARK,labelcolor=WHITE);fig.colorbar(pts,ax=ax,label='Simulation timestamp (s)');style(fig,ax,'Measured TurtleBot3 Odometry Trajectory','Source: actual /odom messages; coordinates and yaw are in the odom frame; meters and radians.');fig.savefig(ss/'02-odometry-trajectory.png',facecolor=DARK);plt.close(fig)
 # 3 laser scan actual retained sample
 s=scan[-1];a0=s['angle_min_rad'];angles=a0+np.arange(len(s['ranges_m']))*s['angle_increment_rad'];ranges=np.array([np.nan if z is None or not np.isfinite(z) else z for z in s['ranges_m']]);mask=np.isfinite(ranges);fig=plt.figure(figsize=(19.2,10.8),dpi=100);ax=fig.add_subplot(111,projection='polar');ax.scatter(angles[mask],ranges[mask],s=10,c=ranges[mask],cmap='plasma');ax.set_ylim(0,s['range_max_m']);ax.grid(color=GRID);ax.set_facecolor(DARK);fig.patch.set_facecolor(DARK);ax.tick_params(colors=WHITE);ax.set_title(f'Actual Gazebo LaserScan · t={s["stamp_s"]:.2f} s · frame {s["frame_id"]}',color=WHITE,fontsize=20,pad=25);fig.text(.04,.025,'Angles: rad · ranges: m · original scan retained in laser_scans.json',color='#b7c7d4');fig.savefig(ss/'03-laser-scan.png',facecolor=DARK);plt.close(fig)
 # 4 command profile
 fig,axs=plt.subplots(2,1,figsize=(19.2,10.8),dpi=100,sharex=True);ct=np.array([float(r['wall_s']) for r in cmd]);vx=np.array([float(r['linear_x_m_s']) for r in cmd]);wz=np.array([float(r['angular_z_rad_s']) for r in cmd]);
 for ax,v,label,col in ((axs[0],vx,'Linear x (m/s)',CYAN),(axs[1],wz,'Angular z (rad/s)',ORANGE)):
  ax.plot(ct,v,color=col,lw=2.5);ax.set_ylabel(label,color=WHITE);ax.tick_params(colors=WHITE);ax.grid(color=GRID,alpha=.7);ax.set_facecolor(DARK)
 axs[1].set_xlabel('Wall time (s)',color=WHITE);fig.patch.set_facecolor(DARK);fig.suptitle('Recorded Velocity Commands During Mapping Run',color=WHITE,fontsize=20,fontweight='bold');fig.text(.04,.02,'Commands generated by the project capture node; robot response is measured separately in odometry.',color='#b7c7d4');fig.savefig(ss/'04-command-profile.png',facecolor=DARK);plt.close(fig)
 # 5 side-by-side map growth snapshots
 ids=sorted(set([0,len(maps)//4,len(maps)//2,3*len(maps)//4,len(maps)-1]));fig,axs=plt.subplots(2,3,figsize=(19.2,10.8),dpi=100);axs=axs.ravel()
 for ax,i in zip(axs,maps and ids):
  gg,mm,ts=maps[i];draw_grid(ax,gg,mm);ax.set_title(f't = {ts:.1f} s',color=WHITE)
 for ax in axs[len(ids):]:ax.axis('off')
 fig.patch.set_facecolor(DARK);fig.suptitle('Occupancy Grid Growth · Recorded SLAM Snapshots',color=WHITE,fontsize=20,fontweight='bold');fig.text(.04,.02,'Each panel is an actual OccupancyGrid snapshot received from slam_toolbox.',color='#b7c7d4');fig.savefig(ss/'05-map-growth.png',facecolor=DARK);plt.close(fig)
 # Charts are the same real-data PNGs under named /charts paths.
 for f in ss.iterdir():Image.open(f).save(ch/f.name)
 # video: map snapshot and separate odom trail, one state per frame, slowed for web viewing.
 for i,(gg,mm,ts) in enumerate(maps):
  mask=tt<=ts;frame_map(fr/f'frame_{i:04d}.png',gg,mm,ts,odom,mask)
 ff=imageio_ffmpeg.get_ffmpeg_exe();vid=a.media_dir/'demo.mp4';subprocess.run([ff,'-hide_banner','-loglevel','error','-y','-framerate','1','-i',str(fr/'frame_%04d.png'),'-vf','setpts=1.2*PTS,fps=30','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(vid)],check=True)
 Image.open(ss/'01-final-map-and-odometry.png').convert('RGB').save(a.media_dir/'cover.webp','WEBP',quality=88);thumb=a.media_dir/'thumbnails';thumb.mkdir()
 for f in sorted(ss.glob('*.png')):
  im=Image.open(f).convert('RGB');im.save(ss/(f.stem+'.webp'),'WEBP',quality=86);im.thumbnail((480,270));im.save(thumb/(f.stem+'.webp'),'WEBP',quality=82)
 captions={'screenshots':[{'file':f.name,'caption':caption,'source':'Actual Gazebo/ROS 2 run-10 results'} for f,caption in [(ss/'01-final-map-and-odometry.png','Final occupancy grid from slam_toolbox beside measured TurtleBot odometry path, kept in their labeled map and odom frames.'),(ss/'02-odometry-trajectory.png','Time-colored x-y path from 2465 actual /odom messages.'),(ss/'03-laser-scan.png','Polar plot of an actual full LaserScan sample received from Gazebo through ros_gz_bridge.'),(ss/'04-command-profile.png','Linear and angular velocity commands sent during the mapping route.'),(ss/'05-map-growth.png','Five actual OccupancyGrid snapshots across the mapping run.')]]}
 (a.media_dir/'captions.json').write_text(json.dumps(captions,indent=2)+'\n');print(json.dumps({'screenshot_count':5,'map_snapshots':len(maps),'video':str(vid),'map_shape':g.shape,'path_length_m':metrics['path_length_m']},indent=2))
if __name__=='__main__':main()

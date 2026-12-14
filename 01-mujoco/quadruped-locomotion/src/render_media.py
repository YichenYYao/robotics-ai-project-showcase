#!/usr/bin/env python3
"""Render actual saved MuJoCo Go2 states into PNGs, charts and H.264 replay."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--run-dir',type=Path,default=ROOT/"results/run-02")
parser.add_argument('--media-dir',type=Path,default=ROOT/"media")
args=parser.parse_args()
RUN=args.run_dir.resolve()
MEDIA=args.media_dir.resolve()
SCREEN=MEDIA/"screenshots"
CHART=MEDIA/"charts"
THUMB=MEDIA/"thumbnails"
for p in (SCREEN,CHART,THUMB): p.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((RUN/"trajectory.csv").open()))
times=np.array([float(r['time_s']) for r in rows])
positions=np.array([[float(r[k]) for k in ('base_x_m','base_y_m','base_z_m')] for r in rows])
quats=np.array([[float(r[f'quat_{q}']) for q in ('w','x','y','z')] for r in rows])
joint_names=json.loads((RUN/"metrics.json").read_text())['joint_names_order']
q=np.array([[float(r[f'{n}_rad']) for n in joint_names] for r in rows])
dq=np.array([[float(r[f'{n}_rad_s']) for n in joint_names] for r in rows])
tau=np.array([[float(r[f'{n}_Nm']) for n in joint_names] for r in rows])
contacts=np.array([int(r['contact_count']) for r in rows])
model=mujoco.MjModel.from_xml_path(str(ROOT/'assets/mujoco_menagerie/unitree_go2/scene.xml'))
model.vis.global_.offwidth=1920
model.vis.global_.offheight=1080
data=mujoco.MjData(model)
cam=mujoco.MjvCamera(); mujoco.mjv_defaultCamera(cam)
cam.type=mujoco.mjtCamera.mjCAMERA_TRACKING
cam.trackbodyid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'base')
cam.distance=1.55; cam.azimuth=135; cam.elevation=-18
cam.lookat[:]=[0,0,.22]
renderer=mujoco.Renderer(model,height=1080,width=1920)

def set_state(i):
    data.qpos[:3]=positions[i]
    data.qpos[3:7]=quats[i]
    data.qpos[7:]=q[i]
    # qvel is not rendered, but setting generalized velocity preserves time state.
    data.qvel[:3]=[float(rows[i]['base_vx_m_s']),float(rows[i]['base_vy_m_s']),float(rows[i]['base_vz_m_s'])]
    for j,name in enumerate(joint_names):
        jid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name)
        data.qvel[model.jnt_dofadr[jid]]=dq[i,j]
    mujoco.mj_forward(model,data)
    renderer.update_scene(data,camera=cam)
    return renderer.render()

def label(rgb,i):
    im=Image.fromarray(rgb)
    # Compact caption is derived from measured trajectory fields.
    from PIL import ImageDraw,ImageFont
    d=ImageDraw.Draw(im,'RGBA')
    d.rounded_rectangle((38,35,730,138),radius=14,fill=(9,18,30,205))
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',31)
    dist=positions[i,0]-positions[0,0]
    phase={'stand':'STAND','trot_forward':'DIAGONAL TROT FORWARD','trot_turn_left':'TURN COMMAND (POSITIVE YAW TARGET)'}.get(rows[i]['phase'],rows[i]['phase'].replace('_',' ').upper())
    d.text((62,51),f"MUJOCO  |  UNITREE GO2  |  {phase}",font=font,fill=(245,248,252,255))
    d.text((62,94),f"t = {times[i]:.2f} s    forward displacement = {dist:+.2f} m",font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',24),fill=(164,222,255,255))
    return np.array(im)

image_by_idx={}
selected=np.unique(np.linspace(0,len(rows)-1,600).astype(int))
codec=imageio_ffmpeg.write_frames
writer=codec(str(MEDIA/'demo.mp4'),(1920,1080),fps=30,codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',quality=8,macro_block_size=1,ffmpeg_log_level='error')
writer.send(None)
snapshot_times=[.5,1.8,3.8,5.9,7.1,9.1,11.5]
snapshot_indices=[int(np.argmin(abs(times-t))) for t in snapshot_times]
for i in selected:
    frame=label(set_state(int(i)),int(i))
    writer.send(frame)
    if int(i) in snapshot_indices:
        name=f'{len(image_by_idx)+1:02d}-{rows[i]["phase"].replace("_","-")}.png'
        path=SCREEN/name
        Image.fromarray(frame).save(path)
        Image.fromarray(frame).save(path.with_suffix('.webp'),quality=88,method=6)
        Image.fromarray(frame).resize((480,270),Image.Resampling.LANCZOS).save(THUMB/(path.stem+'.webp'),quality=84,method=6)
        image_by_idx[int(i)]=name
writer.close()

# Data-derived plots in common portfolio styling.
plt.rcParams.update({'figure.facecolor':'#101722','axes.facecolor':'#101722','savefig.facecolor':'#101722','text.color':'#e8eef8','axes.labelcolor':'#c5d1e0','xtick.color':'#aab7c8','ytick.color':'#aab7c8','axes.edgecolor':'#344255','font.size':12})
def savefig(name):
    plt.tight_layout(); plt.savefig(CHART/name,dpi=130,bbox_inches='tight'); plt.close()
fig,ax=plt.subplots(figsize=(12,6)); ax.plot(positions[:,0]-positions[0,0],positions[:,1]-positions[0,1],color='#55c2ff',lw=2.5); ax.scatter([0],[0],c='#f6b44b',label='start'); ax.scatter([positions[-1,0]-positions[0,0]],[positions[-1,1]-positions[0,1]],c='#70e0a3',label='finish'); ax.set(xlabel='World X displacement (m)',ylabel='World Y displacement (m)',title='Measured Go2 root trajectory'); ax.axis('equal'); ax.grid(alpha=.18); ax.legend(); savefig('01-root-trajectory.png')
fig,ax=plt.subplots(figsize=(12,6));
for leg in ('FL','FR','RL','RR'):
    j=joint_names.index(f'{leg}_thigh_joint'); ax.plot(times,q[:,j],label=leg,lw=1.5)
ax.set(xlabel='Time (s)',ylabel='Thigh joint angle (rad)',title='Actual thigh joint motion'); ax.grid(alpha=.18); ax.legend(ncol=4); savefig('02-joint-motion.png')
fig,ax=plt.subplots(figsize=(12,5)); ax.plot(times,positions[:,2],color='#70e0a3',lw=2); ax.axhline(.27,color='#f6b44b',ls='--',label='home height'); ax.set(xlabel='Time (s)',ylabel='Base height (m)',title='Body height and stability'); ax.grid(alpha=.18); ax.legend(); savefig('03-body-height.png')
fig,ax=plt.subplots(figsize=(12,5)); ax.plot(times,np.linalg.norm(tau,axis=1),color='#ff9c74'); ax.set(xlabel='Time (s)',ylabel='12-joint torque-vector norm (N·m)',title='Actuator effort'); ax.grid(alpha=.18); savefig('04-torque-effort.png')
fig,ax=plt.subplots(figsize=(12,5)); ax.step(times,contacts,where='post',color='#c4a5ff'); ax.set(xlabel='Time (s)',ylabel='Foot-geometries in contact',title='Measured foot contact count'); ax.set_ylim(-.3,4.3); ax.grid(alpha=.18); savefig('05-foot-contact.png')

captions={"screenshots":[]}
turn_indices=[i for i,r in enumerate(rows) if r['phase']=='trot_turn_left']
if turn_indices:
        a,b=turn_indices[0],turn_indices[-1]
        measured=float(np.unwrap(np.array([float(r['yaw_rad']) for r in rows]))[b]-np.unwrap(np.array([float(r['yaw_rad']) for r in rows]))[a])
        target=float(np.mean([float(rows[i]['target_yaw_rate_rad_s']) for i in turn_indices]))
        turn_caption=f"measured turn yaw change={measured:.3f} rad for requested yaw-rate sign {target:+.2f} rad/s"
else:
        turn_caption="no turn phase was recorded"
for i,name in zip(snapshot_indices,image_by_idx.values()):
        captions['screenshots'].append({"file":name,"caption":f"Native MuJoCo rendering replayed from the saved Go2 state trajectory at t={times[i]:.2f} s; control mode={rows[i]['phase']}; {turn_caption}.","source":str(RUN.relative_to(ROOT)/'trajectory.csv'),"state_index":i})
(MEDIA/'captions.json').write_text(json.dumps(captions,indent=2)+'\n')
cover_i=int(np.argmin(abs(times-3.0)))
Image.fromarray(label(set_state(cover_i),cover_i)).resize((1280,720),Image.Resampling.LANCZOS).save(MEDIA/'cover.webp',quality=90,method=6)
renderer.close()
print(json.dumps({"video":str(MEDIA/'demo.mp4'),"video_frames":len(selected),"video_fps":30,"video_seconds":len(selected)/30,"screenshots":len(image_by_idx),"charts":5,"cover":str(MEDIA/'cover.webp'),"rendering":"MuJoCo native offscreen renderer from recorded simulation qpos/qvel states"},indent=2))

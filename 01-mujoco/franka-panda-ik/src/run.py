"""Position/orientation IK and physical parallel-jaw grasping on the Panda."""
import json
from pathlib import Path
from itertools import repeat
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw, ImageFont
from media import Media

root = Path(__file__).resolve().parents[1]
assets = root.parents[1]/'.cache/franka_emika_panda'
media = Media(root)
scene = ET.parse(assets/'scene.xml')
world = scene.find('worldbody')
ET.SubElement(world,'geom',name='table',type='box',pos='.52 0 .045',size='.32 .34 .045',rgba='.20 .29 .39 1')
piece = ET.SubElement(world,'body',name='cube',pos='.49 -.18 .111')
ET.SubElement(piece,'freejoint')
ET.SubElement(piece,'geom',name='payload',type='box',size='.021 .021 .021',
              rgba='.98 .45 .12 1',mass='.055',friction='1.8 .035 .005',condim='4')
scene.find('visual/global').attrib.update(offwidth='1920',offheight='1080')
model = mj.MjModel.from_xml_string(ET.tostring(scene.getroot(),encoding='unicode'),
                                   {str(p.relative_to(assets)):p.read_bytes() for p in assets.rglob('*') if p.is_file()})
sim = mj.MjData(model)
ik = mj.MjData(model)
hand = model.body('hand').id
cube = model.body('cube').id
tcp_local = np.array([0.,0.,.1034])
rotation = np.diag([1.,-1.,-1.])
jacp,jacr = np.zeros((3,model.nv)),np.zeros((3,model.nv))
def tcp(d):
    return d.xpos[hand]+d.xmat[hand].reshape(3,3)@tcp_local

def solve(goal, start):
    ik.qpos[:] = sim.qpos
    ik.qpos[:7] = start
    for _ in range(140):
        mj.mj_forward(model,ik)
        pos = tcp(ik)
        error = np.r_[goal-pos, Rotation.from_matrix(rotation@ik.xmat[hand].reshape(3,3).T).as_rotvec()]
        if np.linalg.norm(error) < 1e-4:
            break
        mj.mj_jac(model,ik,jacp,jacr,pos,hand)
        J = np.r_[jacp[:,:7],jacr[:,:7]]
        step = J.T @ np.linalg.solve(J@J.T+np.eye(6)*.002**2,error)
        ik.qpos[:7] = np.clip(ik.qpos[:7]+np.clip(step,-.12,.12),
                             model.actuator_ctrlrange[:7,0],model.actuator_ctrlrange[:7,1])
    return ik.qpos[:7].copy()

camera=mj.MjvCamera()
camera.lookat[:]=[.38,0,.25]
camera.distance=1.65
camera.azimuth=126
camera.elevation=-26
renderer=mj.Renderer(model,1080,1920)
font=ImageFont.truetype('DejaVuSans.ttf',36)
def render(label, trial):
    renderer.update_scene(sim,camera=camera)
    frame=Image.fromarray(renderer.render())
    draw=ImageDraw.Draw(frame)
    draw.rounded_rectangle((45,45,1110,170),radius=18,fill='#101927')
    draw.text((75,60),'MuJoCo  /  Franka Panda  /  Contact-based pick and place',font=font,fill='white')
    draw.text((75,112),f'Target {trial}  ·  {label}  ·  t = {sim.time:.2f} s',font=font,fill='#69e4ce')
    return frame

outcomes=[]
trajectory=[]
def run(record):
    for trial,target in enumerate(([.55,.20],[.68,.08]),1):
        mj.mj_resetDataKeyframe(model,sim,0)
        sim.qpos[9:12]=[.49,-.18,.111]
        mj.mj_forward(model,sim)
        start=tcp(sim)
        q=sim.qpos[:7].copy()
        peak=0.
        path=[
            ('01-approach',[.49,-.18,.29],255,2.0),
            ('02-descent',[.49,-.18,.111],255,1.4),
            ('03-grasp',[.49,-.18,.111],0,1.0),
            ('04-lift',[.49,-.18,.30],0,1.5),
            ('05-transfer',[*target,.30],0,1.6),
            ('06-placement',[*target,.112],0,1.5),
            ('07-release',[*target,.112],255,1.0),
            ('08-retreat',[*target,.30],255,1.4),
        ]
        for label,end,grip,seconds in path:
            steps=round(seconds*500)
            for i in range(steps):
                frac=min(1., i/(steps*.83))
                frac=frac**2*(3-2*frac)
                if i%10==0:
                    q=solve(start+(np.array(end)-start)*frac,q)
                sim.ctrl[:7]=q
                sim.ctrl[7]=grip
                mj.mj_step(model,sim)
                peak=max(peak,float(sim.xpos[cube,2]))
                if i%10==0:
                    trajectory.append([trial,sim.time,*tcp(sim),*sim.xpos[cube]])
                if record and i%50==0:
                    yield from repeat(render(label[3:].capitalize(),trial),3)
            start=np.array(end)
            if record and trial==1:
                media.shot(label,render(label[3:].capitalize(),trial))
        error=float(np.linalg.norm(sim.xpos[cube,:2]-target))
        outcomes.append(dict(target_xy_m=target,placed_xyz_m=sim.xpos[cube].tolist(),
                             horizontal_error_m=error,peak_cube_height_m=peak,
                             success=bool(error<.035 and peak>.25 and sim.xpos[cube,2]<.14)))
        print(outcomes[-1],flush=True)
    np.savetxt(root/'results/trajectory.csv',trajectory,delimiter=',',
               header='trial,time,tcp_x,tcp_y,tcp_z,cube_x,cube_y,cube_z',comments='')
    (root/'metrics.json').write_text(json.dumps(outcomes,indent=2))

import sys
if '--verify' in sys.argv:
    list(run(False))
else:
    media.video(run(True))
assert all(row['success'] for row in outcomes)

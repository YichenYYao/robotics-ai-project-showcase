"""Position/orientation IK and physical parallel-jaw grasping on the Panda."""
import argparse,csv,json,sys
from pathlib import Path
from itertools import repeat
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parents[1]
assets = root.parents[1]/'.cache/franka_emika_panda'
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

joint_specs=[]
for jid in range(model.njnt):
    jname=mj.mj_id2name(model,mj.mjtObj.mjOBJ_JOINT,jid)
    if jname and int(model.jnt_type[jid])!=int(mj.mjtJoint.mjJNT_FREE):
        joint_specs.append((jname,jid,int(model.jnt_qposadr[jid]),int(model.jnt_dofadr[jid])))

def robot_description():
    names=[]
    for bid in range(model.nbody):
        names.append(dict(name=mj.mj_id2name(model,mj.mjtObj.mjOBJ_BODY,bid),
                          parent=mj.mj_id2name(model,mj.mjtObj.mjOBJ_BODY,int(model.body_parentid[bid])) if bid else None))
    joints=[]
    for name,jid,qa,da in joint_specs:
        typ=int(model.jnt_type[jid]); limited=bool(model.jnt_limited[jid])
        joints.append(dict(name=name,type=typ,position_index=qa,velocity_index=da,
                           range=list(map(float,model.jnt_range[jid])) if limited else None))
    return dict(model='Franka Emika Panda (MuJoCo Menagerie)',up_axis='Z',length_unit='m',angle_unit='rad',
                quaternion_order='XYZW in telemetry CSV',joint_order=[j[0] for j in joint_specs],joints=joints,bodies=names,
                gripper_actuator='actuator8; raw control 0=closed, 255=open')

outcomes=[]
trajectory=[]
def run(early_release=False):
    targets=([.55,.20],) if early_release else ([.55,.20],[.68,.08])
    for trial,target in enumerate(targets,1):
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
                actual_grip=255 if early_release and label=='04-lift' and i>=275 else grip
                sim.ctrl[7]=actual_grip
                mj.mj_step(model,sim)
                peak=max(peak,float(sim.xpos[cube,2]))
                if i%10==0:
                    tcp_quat=Rotation.from_matrix(sim.xmat[hand].reshape(3,3)).as_quat()
                    cube_quat=Rotation.from_quat(sim.xquat[cube][[1,2,3,0]]).as_quat()
                    row=[trial,sim.time,*tcp(sim),*tcp_quat,*sim.xpos[cube],*cube_quat,actual_grip,int(early_release)]
                    for _name,_jid,_qa,_da in joint_specs: row.extend([sim.qpos[_qa],sim.qvel[_da]])
                    trajectory.append(row)
            start=np.array(end)
        error=float(np.linalg.norm(sim.xpos[cube,:2]-target))
        outcomes.append(dict(target_xy_m=target,placed_xyz_m=sim.xpos[cube].tolist(),
                             horizontal_error_m=error,peak_cube_height_m=peak,
                             success=bool(error<.035 and peak>.25 and sim.xpos[cube,2]<.14)))
        print(outcomes[-1],flush=True)
    return outcomes

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--telemetry-dir',required=True);ap.add_argument('--early-release',action='store_true');args=ap.parse_args()
    out=Path(args.telemetry_dir)
    if out.exists(): raise FileExistsError(f'Refusing to overwrite {out}')
    out.mkdir(parents=True)
    result=run(args.early_release)
    header=['trial','time_s','tcp_x_m','tcp_y_m','tcp_z_m','tcp_qx','tcp_qy','tcp_qz','tcp_qw',
            'cube_x_m','cube_y_m','cube_z_m','cube_qx','cube_qy','cube_qz','cube_qw','gripper_control_raw','forced_early_release']
    for name,_jid,_qa,_da in joint_specs: header.extend([f'qpos_{name}',f'qvel_{name}'])
    with (out/'trajectory.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(trajectory)
    detail=dict(execution='MuJoCo physical simulation',sample_rate_hz=50,simulation_timestep_s=float(model.opt.timestep),
                coordinate_frame='MuJoCo world, Z up',length_unit='m',angle_unit='rad',time_unit='s',
                rotation_representation='quaternion XYZW',joint_order=[j[0] for j in joint_specs],
                failure_mode='forced early gripper release during lift' if args.early_release else None,
                outcomes=result,robot_description=robot_description())
    (out/'metadata.json').write_text(json.dumps(detail,indent=2))
    print(json.dumps({'telemetry_dir':str(out),'rows':len(trajectory),'outcomes':result},indent=2),flush=True)

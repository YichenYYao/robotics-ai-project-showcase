"""Run a MuJoCo inverted pendulum with bounded PD and a measured disturbance."""
import argparse, csv
from pathlib import Path
import mujoco
import numpy as np

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',default='configs/pendulum.xml'); ap.add_argument('--out',default='results'); ap.add_argument('--initial-angle',type=float,default=0.28); args=ap.parse_args()
    model=mujoco.MjModel.from_xml_path(args.model); data=mujoco.MjData(model)
    dt=model.opt.timestep; total=6.0; n=round(total/dt)
    kp,kd=18.0,4.2; rows=[]
    data.qpos[0]=args.initial_angle
    for i in range(n):
        t=i*dt; theta=float(data.qpos[0]); rate=float(data.qvel[0])
        # Disturbance is a reproducible external torque pulse from 3.00 to 3.08 s.
        disturb=1.1 if 3.0 <= t < 3.08 else 0.0
        torque=np.clip(-kp*theta-kd*rate,-8,8)
        data.qfrc_applied[0]=disturb
        data.ctrl[0]=torque
        if i%10==0: rows.append((t,theta,rate,torque,disturb))
        mujoco.mj_step(model,data)
    Path(args.out).mkdir(parents=True,exist_ok=True)
    with open(Path(args.out)/'response.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['time_s','angle_rad','angular_velocity_rad_s','control_torque_nm','disturbance_torque_nm']); w.writerows(rows)
    r=np.asarray(rows); tail=r[r[:,0]>=5.0,1]
    metrics={'timestep_s':dt,'duration_s':total,'initial_angle_rad':args.initial_angle,'kp':kp,'kd':kd,'torque_limit_nm':8.0,
      'disturbance_nm':1.1,'disturbance_interval_s':[3.0,3.08],'final_angle_rad':float(r[-1,1]),
      'max_abs_angle_after_disturbance_rad':float(np.max(np.abs(r[(r[:,0]>=3)&(r[:,0]<=4),1]))),
      'settling_time_2pct_s':None,'steady_state_rms_angle_rad':float(np.sqrt(np.mean(tail**2)))}
    band=0.02*0.28
    for j in range(len(r)):
        if r[j,0]>=3 and np.all(np.abs(r[j:,1])<band): metrics['settling_time_2pct_s']=float(r[j,0]-3.0); break
    import json
    Path(args.out,'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics),flush=True)
if __name__=='__main__': main()

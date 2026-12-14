"""Nonlinear receding-horizon tracking of a curved reference with a kinematic bicycle."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, Bounds

def reference(x):
    y=1.0*np.sin(.30*x)+.25*np.sin(.75*x)
    dy=.30*np.cos(.30*x)+.1875*np.cos(.75*x)
    ddy=-.09*np.sin(.30*x)-.140625*np.sin(.75*x)
    return y, float(np.arctan(dy)), float(ddy/(1+dy*dy)**1.5)

def wrap(a): return (a+np.pi)%(2*np.pi)-np.pi

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",required=True); args=ap.parse_args()
    out=Path(args.out)
    if out.exists(): raise FileExistsError(f"Refusing to overwrite existing run directory: {out}")
    out.mkdir(parents=True)
    cfg=json.load(open('configs/mpc.json')); dt=cfg['timestep_s']; v=cfg['speed_mps']; L=cfg['wheelbase_m']; N=cfg['horizon_steps']; end=22.0
    x,y,yaw=cfg['initial_state'].values(); steps=round(end/dt); warm=np.zeros(N); rows=[]; started=time.time()
    low,high=-cfg['steering_limit_rad'],cfg['steering_limit_rad']
    for i in range(steps):
        t=i*dt
        if abs(t-cfg['disturbance']['time_s'])<dt/2: yaw=wrap(yaw+cfg['disturbance']['yaw_impulse_rad'])
        def objective(u):
            xx,yy,hh=x,y,yaw; total=0.; last=0.
            for k,steer in enumerate(u):
                xx+=v*np.cos(hh)*dt; yy+=v*np.sin(hh)*dt; hh=wrap(hh+v/L*np.tan(steer)*dt)
                yr,hr,_=reference(xx); ey=yy-yr; eh=wrap(hh-hr)
                total+=25*ey*ey+3*eh*eh+.18*steer*steer+.5*(steer-last)**2
                last=steer
            yr,_hr,_=reference(xx); total+=60*(yy-yr)**2
            return total
        res=minimize(objective,warm,method='SLSQP',bounds=Bounds(np.full(N,low),np.full(N,high)),
                     options={'maxiter':45,'ftol':1e-5,'disp':False})
        steer=float(np.clip(res.x[0] if res.success else warm[0],low,high))
        x+=v*np.cos(yaw)*dt; y+=v*np.sin(yaw)*dt; yaw=wrap(yaw+v/L*np.tan(steer)*dt)
        yr,hr,kappa=reference(x); ey=y-yr; eh=wrap(yaw-hr)
        rows.append((t,x,y,yaw,yr,hr,ey,eh,steer,kappa,float(res.success),float(res.fun)))
        warm=np.r_[res.x[1:],res.x[-1]] if res.success else warm
    cols=['time_s','x_m','y_m','yaw_rad','reference_y_m','reference_yaw_rad','lateral_error_m','heading_error_rad','steering_rad','reference_curvature_1_m','optimizer_success','predicted_cost']
    with open(out/'trajectory.csv','w',newline='') as f: wri=csv.writer(f);wri.writerow(cols);wri.writerows(rows)
    a=np.array(rows); after=a[a[:,0]>=cfg['disturbance']['time_s']]; m={'solver':'SciPy SLSQP nonlinear receding-horizon MPC','duration_s':end,'timestep_s':dt,'samples':len(a),'horizon_steps':N,'wheelbase_m':L,'speed_mps':v,'initial_lateral_offset_m':cfg['initial_state']['y_m'],'disturbance_time_s':cfg['disturbance']['time_s'],'disturbance_yaw_impulse_rad':cfg['disturbance']['yaw_impulse_rad'],'rms_lateral_error_m':float(np.sqrt(np.mean(a[:,6]**2))),'max_abs_lateral_error_m':float(np.max(np.abs(a[:,6]))),'post_disturbance_rms_lateral_error_m':float(np.sqrt(np.mean(after[:,6]**2))),'final_lateral_error_m':float(a[-1,6]),'final_x_m':float(a[-1,1]),'max_abs_steering_rad':float(np.max(np.abs(a[:,8]))),'optimizer_success_rate':float(np.mean(a[:,10])),'wall_time_s':float(time.time()-started)}
    (out/'metrics.json').write_text(json.dumps(m,indent=2)+'\n'); print(json.dumps(m),flush=True)
if __name__=='__main__': main()

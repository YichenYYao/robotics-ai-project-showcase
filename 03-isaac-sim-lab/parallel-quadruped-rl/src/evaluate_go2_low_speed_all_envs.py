#!/usr/bin/env python3
"""Evaluate Go2 velocity tracking using explicit body-frame accuracy and posture metrics."""
import argparse,csv,json,sys
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_rl.entrypoints.common import create_isaaclab_env
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper,check_rsl_rl_version,create_rsl_rl_runner,handle_deprecated_rsl_rl_cfg
from go2_low_speed_curriculum import configure

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--steps',type=int,default=500);p.add_argument('--seed',type=int,required=True);p.add_argument('--num-envs',type=int,default=16);add_launcher_args(p);a=p.parse_args();a.frontend='torch';sys.argv=[sys.argv[0]];a.output.mkdir(parents=True,exist_ok=False)
 task='Isaac-Velocity-Flat-UnitreeGo2';cfg,agent=resolve_task_config(task,'rsl_rl_cfg_entry_point',play_mode=True);agent=handle_deprecated_rsl_rl_cfg(agent,check_rsl_rl_version());cfg.scene.num_envs=a.num_envs;cfg.seed=a.seed;cfg.sim.device=a.device;agent.device=a.device;configure(cfg)
 with launch_simulation(cfg,a):
  import torch
  env=RslRlVecEnvWrapper(create_isaaclab_env(task,cfg,a,convert_marl_to_single_agent=False),clip_actions=agent.clip_actions)
  try:
   core=env.unwrapped;runner=create_rsl_rl_runner(env,agent);runner.load(str(a.checkpoint));policy=runner.get_inference_policy(device=core.device);obs,_=env.reset();robot=core.scene['robot'];names=list(robot.data.joint_names);cmd_mgr=core.command_manager;env_count=a.num_envs;lin_errors=[];yaw_errors=[];height_errors=[];failure_count=torch.zeros(env_count,device=core.device);rewards=[]
   traj=a.output/'trajectory-all-envs.csv'
   with traj.open('x',newline='') as f,torch.inference_mode():
    w=csv.writer(f);w.writerow(['environment','time_s','step','root_x_m','root_y_m','root_z_m','quat_w','quat_x','quat_y','quat_z','base_vx_mps','base_vy_mps','base_vz_mps','base_wz_radps','cmd_vx_mps','cmd_vy_mps','cmd_wz_radps','linear_velocity_error_mps','yaw_velocity_error_radps','reward','done']+[f'qpos_{n}_rad' for n in names]+[f'qvel_{n}_radps' for n in names])
    for step in range(a.steps):
     obs,r,done,_=env.step(policy(obs));rewards.extend(r.detach().cpu().tolist());failure_count+=done.float();cmd=cmd_mgr.get_command('base_velocity')[:,:3];lin=robot.data.root_lin_vel_b[:,:2];yaw=robot.data.root_ang_vel_b[:,2];linerr=torch.linalg.vector_norm(cmd[:,:2]-lin,dim=1);yawerr=torch.abs(cmd[:,2]-yaw);z=robot.data.root_pos_w[:,2]-core.scene.env_origins[:,2];herr=torch.abs(z-0.4);lin_errors.append(linerr);yaw_errors.append(yawerr);height_errors.append(herr)
     if step%5==0:
      with traj.open('a',newline='') as f:
       w=csv.writer(f)
       for i in range(env_count):
        pos=robot.data.root_pos_w[i]-core.scene.env_origins[i];quat=robot.data.root_quat_w[i];vel=robot.data.root_lin_vel_b[i];ang=robot.data.root_ang_vel_b[i];c=cmd[i];q=robot.data.joint_pos[i];qd=robot.data.joint_vel[i]
        w.writerow([i,(step+1)*core.step_dt,step,*pos.detach().cpu().tolist(),*quat.detach().cpu().tolist(),*vel.detach().cpu().tolist(),float(ang[2]),*c.detach().cpu().tolist(),float(linerr[i]),float(yawerr[i]),float(r[i]),bool(done[i]),*q.detach().cpu().tolist(),*qd.detach().cpu().tolist()])
   linm=torch.stack(lin_errors);yawm=torch.stack(yaw_errors);hm=torch.stack(height_errors);per=[]
   for i in range(env_count):
    lm=float(linm[:,i].mean().cpu());ym=float(yawm[:,i].mean().cpu());h=float(hm[:,i].mean().cpu());fail=int(failure_count[i].cpu());per.append({'environment':i,'mean_planar_velocity_error_mps':lm,'mean_yaw_rate_error_radps':ym,'mean_base_height_error_m':h,'termination_events':fail,'success':lm<0.35 and ym<0.30 and h<0.08 and fail==0})
   metrics={'task':task,'checkpoint':a.checkpoint.name,'seed':a.seed,'num_envs':env_count,'steps_per_environment':a.steps,'dt_s':float(core.step_dt),'simulation_seconds':a.steps*float(core.step_dt),'device':str(core.device),'coordinate_frame':'velocity errors in robot base frame; trajectory position in environment-local world frame (+Z up)','position_unit':'m','velocity_unit':'m/s','yaw_rate_unit':'rad/s','quaternion_order':'WXYZ','joint_names':names,'joint_order':'Isaac Lab articulation order','mean_planar_velocity_error_mps':float(linm.mean().cpu()),'mean_yaw_rate_error_radps':float(yawm.mean().cpu()),'mean_base_height_error_m':float(hm.mean().cpu()),'mean_reward':sum(rewards)/max(1,len(rewards)),'explicit_success_criteria':{'mean_planar_velocity_error_mps_lt':0.35,'mean_yaw_rate_error_radps_lt':0.30,'mean_base_height_error_m_lt':0.08,'termination_events':0},'successes':sum(x['success'] for x in per),'success_rate_percent':100*sum(x['success'] for x in per)/env_count,'per_environment':per}
   (a.output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');print(json.dumps(metrics,indent=2),flush=True)
  finally:env.close()
if __name__=='__main__':main()

"""Record a fresh Isaac Lab Unitree Go2 PPO rollout as structured CSV telemetry."""
import argparse, csv, json, sys
from pathlib import Path
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_rl.entrypoints.common import create_isaaclab_env
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path); p.add_argument('--output',required=True,type=Path)
    p.add_argument('--steps',type=int,default=240); p.add_argument('--seed',type=int,default=421); p.add_argument('--num_envs',type=int,default=1)
    add_launcher_args(p); a=p.parse_args(); a.frontend='torch'; sys.argv=[sys.argv[0]]
    a.output.mkdir(parents=True,exist_ok=False)
    task='Isaac-Velocity-Flat-UnitreeGo2'; cfg,agent=resolve_task_config(task,'rsl_rl_cfg_entry_point',play_mode=True)
    agent=handle_deprecated_rsl_rl_cfg(agent,check_rsl_rl_version()); cfg.scene.num_envs=a.num_envs; cfg.seed=a.seed; cfg.sim.device=a.device
    with launch_simulation(cfg,a):
        import torch
        env=RslRlVecEnvWrapper(create_isaaclab_env(task,cfg,a,convert_marl_to_single_agent=False),clip_actions=agent.clip_actions)
        try:
            core=env.unwrapped; runner=create_rsl_rl_runner(env,agent); runner.load(str(a.checkpoint)); policy=runner.get_inference_policy(device=core.device)
            obs,_=env.reset(); robot=core.scene['robot']; names=list(robot.data.joint_names)
            command_names=[]
            for name in ('base_velocity','velocity_command'):
                try: core.command_manager.get_command(name); command_names=[name]; break
                except Exception: pass
            with (a.output/'trajectory.csv').open('x',newline='') as f, torch.inference_mode():
                writer=csv.writer(f); header=['time_s','step','env','root_x_m','root_y_m','root_z_m','root_qw','root_qx','root_qy','root_qz','v_x_mps','v_y_mps','v_z_mps','w_x_rps','w_y_rps','w_z_rps','reward','done']
                header += [f'qpos_{n}_rad' for n in names]+[f'qvel_{n}_radps' for n in names]
                if command_names: header += ['cmd_vx_mps','cmd_vy_mps','cmd_wz_rps']
                writer.writerow(header); rewards=[]; terminated=0
                for step in range(a.steps):
                    obs,reward,done,_=env.step(policy(obs)); terminated+=int(done.sum().item()); rewards.extend(reward.detach().cpu().tolist())
                    d=robot.data; pos=d.root_pos_w.torch-core.scene.env_origins; quat=d.root_quat_w.torch
                    lin=d.root_lin_vel_w.torch; ang=d.root_ang_vel_w.torch; q=d.joint_pos.torch; qd=d.joint_vel.torch
                    extras=core.command_manager.get_command(command_names[0])[:,:3].detach().cpu().tolist() if command_names else None
                    for i in range(a.num_envs):
                        row=[(step+1)*core.step_dt,step,i,*pos[i].detach().cpu().tolist(),*quat[i].detach().cpu().tolist(),*lin[i].detach().cpu().tolist(),*ang[i].detach().cpu().tolist(),float(reward[i]),bool(done[i])]
                        row += q[i].detach().cpu().tolist()+qd[i].detach().cpu().tolist()
                        if extras: row+=extras[i]
                        writer.writerow(row)
            m={'task':task,'checkpoint':a.checkpoint.name,'seed':a.seed,'num_envs':a.num_envs,'steps':a.steps,'dt_s':float(core.step_dt),'samples':a.steps*a.num_envs,'coordinate_frame':'environment-local world frame; +Z up; XY ground plane','position_unit':'m','angle_unit':'rad','quaternion_order':'WXYZ (Isaac Lab root_quat_w)','joint_names':names,'joint_order':'Isaac Lab articulation order','mean_reward':sum(rewards)/max(1,len(rewards)),'reward_samples':len(rewards),'done_events':terminated,'command_name':command_names[0] if command_names else None}
            (a.output/'metrics.json').write_text(json.dumps(m,indent=2)+'\n'); print(json.dumps(m,indent=2),flush=True)
        finally: env.close()
if __name__=='__main__': main()

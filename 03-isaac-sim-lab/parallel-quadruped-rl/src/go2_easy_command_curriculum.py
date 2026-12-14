#!/usr/bin/env python3
"""Train Go2 PPO with a bounded easy-command curriculum and stronger tracking reward."""
import argparse,sys
from isaaclab.app import add_launcher_args,launch_simulation
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper,check_rsl_rl_version,create_rsl_rl_runner,handle_deprecated_rsl_rl_cfg

def configure(cfg):
    cmd=cfg.commands.base_velocity
    cmd.ranges.lin_vel_x=(0.2,0.6);cmd.ranges.lin_vel_y=(-0.2,0.2);cmd.ranges.ang_vel_z=(-0.4,0.4)
    cmd.heading_command=False;cmd.rel_heading_envs=0.0;cmd.resampling_time_range=(5.0,5.0)
    cfg.rewards.track_lin_vel_xy_exp.weight=3.0
    cfg.rewards.track_ang_vel_z_exp.weight=1.5

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--iterations',type=int,default=500);p.add_argument('--seed',type=int,required=True);p.add_argument('--num-envs',type=int,default=256);add_launcher_args(p);a=p.parse_args();sys.argv=[sys.argv[0]]
    task='Isaac-Velocity-Flat-UnitreeGo2';cfg,_=resolve_task_config(task,None,play_mode=False);_,agent=resolve_task_config(task,'rsl_rl_cfg_entry_point',play_mode=False)
    agent=handle_deprecated_rsl_rl_cfg(agent,check_rsl_rl_version());cfg.scene.num_envs=a.num_envs;cfg.seed=agent.seed=a.seed;cfg.sim.device=a.device;agent.device=a.device;configure(cfg);cfg.log_dir='output'
    with launch_simulation(cfg,a):
        import gymnasium as gym
        from isaaclab.utils.io import dump_yaml
        env=RslRlVecEnvWrapper(gym.make(task,cfg=cfg),clip_actions=agent.clip_actions)
        try:
            runner=create_rsl_rl_runner(env,agent,log_dir='output');dump_yaml('output/environment.yaml',cfg);dump_yaml('output/agent.yaml',agent)
            runner.learn(num_learning_iterations=a.iterations,init_at_random_ep_len=True);runner.save('output/model_final.pt')
        finally:env.close()
if __name__=='__main__':main()

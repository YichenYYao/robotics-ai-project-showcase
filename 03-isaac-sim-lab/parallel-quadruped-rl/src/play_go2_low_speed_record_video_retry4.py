#!/usr/bin/env python3
"""Play the low-speed Go2 checkpoint under its matching curriculum and record 500 Kit frames."""
import argparse,sys
from pathlib import Path
from isaaclab.app import add_launcher_args,launch_simulation
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_rl.entrypoints.common import (apply_video_recording,create_isaaclab_env,enable_cameras_for_video,pre_launch_video_config,run_playback)
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper,check_rsl_rl_version,create_rsl_rl_runner,handle_deprecated_rsl_rl_cfg
from go2_low_speed_curriculum import configure

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--output_dir',required=True,type=Path);p.add_argument('--seed',type=int,default=507);p.add_argument('--num_envs',type=int,default=1);p.add_argument('--video',action='store_true');p.add_argument('--video_length',type=int,default=500);p.add_argument('--video_interval',type=int,default=0);p.add_argument('--real_time',action='store_true',help='Pace playback to simulation time');add_launcher_args(p);a=p.parse_args();sys.argv=[sys.argv[0]];a.frontend='torch'
 if not a.checkpoint.is_file():raise SystemExit(f'Missing checkpoint: {a.checkpoint}')
 if a.output_dir.exists():raise SystemExit(f'Refusing existing output directory: {a.output_dir}')
 a.output_dir.mkdir(parents=True);a.output_dir=a.output_dir.resolve();a.video=True;enable_cameras_for_video(a)
 task='Isaac-Velocity-Flat-UnitreeGo2';cfg,agent=resolve_task_config(task,'rsl_rl_cfg_entry_point',play_mode=True);agent=handle_deprecated_rsl_rl_cfg(agent,check_rsl_rl_version());cfg.scene.num_envs=a.num_envs;cfg.seed=a.seed;cfg.sim.device=a.device;agent.device=a.device;configure(cfg)
 pre_launch_video_config(cfg,a);apply_video_recording(cfg,str(a.output_dir),a,subdir='play',checkpoint_path=str(a.checkpoint))
 with launch_simulation(cfg,a):
  env=create_isaaclab_env(task,cfg,a,convert_marl_to_single_agent=False)
  try:
   env=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions);runner=create_rsl_rl_runner(env,agent);runner.load(str(a.checkpoint));policy=runner.get_inference_policy(device=env.unwrapped.device);obs=env.get_observations()
   def step():
    nonlocal obs
    obs,_,dones,_=env.step(policy(obs));policy.reset(dones)
   run_playback(step,dt=env.unwrapped.step_dt,args_cli=a,env_cfg=cfg)
  finally:env.close()
if __name__=='__main__':main()

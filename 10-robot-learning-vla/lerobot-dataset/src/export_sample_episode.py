#!/usr/bin/env python3
"""Export one episode from a local LeRobot PushT dataset cache.

Example:
  python src/export_sample_episode.py --dataset-root /path/to/lerobot-pusht
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results/public-expert-episode-001'))
    parser.add_argument('--episode-index', type=int, default=0)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(f'Refusing to overwrite {args.output}')
    ds = LeRobotDataset(repo_id='lerobot/pusht', root=str(args.dataset_root), revision='v3.0')
    episodes = ds.meta.episodes
    episode = episodes[args.episode_index]
    start, end = int(episode['dataset_from_index']), int(episode['dataset_to_index'])
    args.output.mkdir(parents=True)
    rows=[]
    sample_indices={start, start+(end-start)//2, end-1}
    for global_index in range(start,end):
        s=ds[global_index]
        state=s['observation.state'].detach().cpu().numpy().astype(float)
        action=s['action'].detach().cpu().numpy().astype(float)
        row={'frame_index':int(s['frame_index']),'timestamp_s':float(s['timestamp']),
             'agent_x_environment_units':state[0],'agent_y_environment_units':state[1],
             'action_x_environment_units':action[0],'action_y_environment_units':action[1],
             'reward':float(s['next.reward']),'done':bool(s['next.done']),'success':bool(s['next.success'])}
        rows.append(row)
        if global_index in sample_indices:
            image=s['observation.image'].detach().cpu().numpy().transpose(1,2,0)
            if image.dtype != np.uint8: image=np.clip(image*255,0,255).astype(np.uint8)
            Image.fromarray(image).resize((768,768),Image.Resampling.NEAREST).save(args.output/f"frame-{row['frame_index']:04d}.png")
    with (args.output/'trajectory.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    metadata={'dataset_repo_id':'lerobot/pusht','revision':'v3.0','commit':'b1c3ecbae7f244acc039a3dbc255a00dad1372b9','license':'MIT per official dataset card','episode_index':args.episode_index,'frames':len(rows),'fps':ds.fps,'terminal_success':rows[-1]['success'],'coordinate_frame':'PushT simulator image/environment plane; native environment coordinates','units':'pixel-like environment units; not meters or radians','source_type':'public demonstration dataset replay; not self-collected and not policy output'}
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'frames':len(rows),'terminal_success':rows[-1]['success'],'output':str(args.output)},indent=2))
if __name__=='__main__': main()

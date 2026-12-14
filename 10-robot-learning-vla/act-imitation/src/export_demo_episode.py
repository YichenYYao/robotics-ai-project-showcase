#!/usr/bin/env python3
"""Export one attributed public PushT demonstration episode as state/action CSV and frames."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/public-expert-episode-001"
if OUT.exists():
    raise FileExistsError(f"Refusing to overwrite existing export {OUT}")
OUT.mkdir(parents=True)
dataset_root=ROOT/".cache/huggingface/hub/datasets--lerobot--pusht/snapshots/b1c3ecbae7f244acc039a3dbc255a00dad1372b9"
ds=LeRobotDataset(repo_id="lerobot/pusht",root=str(dataset_root),revision="v3.0")
episode=ds.meta.episodes[0]
start,end=int(episode["dataset_from_index"]),int(episode["dataset_to_index"])
rows=[]
sample_frames={0,"middle","last"}
for global_index in range(start,end):
    s=ds[global_index]
    ep_frame=int(s["frame_index"])
    state=s["observation.state"].detach().cpu().numpy().astype(float)
    action=s["action"].detach().cpu().numpy().astype(float)
    rows.append({"frame_index":ep_frame,"timestamp_s":float(s["timestamp"]),"agent_x_environment_units":state[0],"agent_y_environment_units":state[1],"action_x_environment_units":action[0],"action_y_environment_units":action[1],"reward":float(s["next.reward"]),"done":bool(s["next.done"]),"success":bool(s["next.success"])})
    if ep_frame in (0,(end-start)//2,end-start-1):
        image=s["observation.image"].detach().cpu().numpy().transpose(1,2,0)
        if image.dtype != np.uint8:
            image=np.clip(image*255.0,0,255).astype(np.uint8)
        Image.fromarray(image).resize((768,768),Image.Resampling.NEAREST).save(OUT/f"frame-{ep_frame:04d}.png")
with (OUT/"trajectory.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
meta={"dataset_repo_id":"lerobot/pusht","revision":"v3.0","commit":"b1c3ecbae7f244acc039a3dbc255a00dad1372b9","license":"MIT per official dataset card","episode_index":0,"task":"Push the T-shaped block onto the T-shaped target.","frames":len(rows),"fps":ds.fps,"terminal_success":rows[-1]["success"],"coordinate_frame":"PushT simulator image/environment plane; raw coordinates preserve source convention","units":"Native PushT environment coordinates (pixel-like values, observed range about 0–512); not meters or radians","fields":{"agent_x_environment_units":"demonstrated agent point x","agent_y_environment_units":"demonstrated agent point y","action_x_environment_units":"demonstrated target/control point x","action_y_environment_units":"demonstrated target/control point y"},"source_type":"public demonstration dataset replay; not collected by this project and not ACT policy output"}
(OUT/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
print(json.dumps({"output":str(OUT),"frames":len(rows),"first_state":rows[0],"last_state":rows[-1]},indent=2))

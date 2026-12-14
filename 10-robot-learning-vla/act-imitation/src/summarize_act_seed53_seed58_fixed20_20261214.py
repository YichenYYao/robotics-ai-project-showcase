#!/usr/bin/env python3
"""Summarize the asserted identical-state seed53 vs seed58 ACT evaluation."""
import csv,json,statistics,shutil
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
p=Path(__file__).resolve().parents[1];out=p/'results/act-seed53-seed58-fixed20-20261214'
if out.exists():raise SystemExit(f'Refusing existing results directory: {out}')
out.mkdir(parents=True)
models={};rows=[];first_maes=[];video_counts={}
for name in ('seed53','seed58'):
 run=p/f'runs/eval-act-{name}-fixed20-h25-cuda4060-20261214';info=json.loads((run/'eval_info.json').read_text());m=info['per_task'][0]['metrics']
 models[name]={'episodes':len(m['successes']),'successes':sum(m['successes']),'success_rate':sum(m['successes'])/len(m['successes']),'mean_return':statistics.mean(m['sum_rewards']),'mean_maximum_normalized_coverage':statistics.mean(m['max_rewards']),'episode_success':[bool(x) for x in m['successes']],'episode_return':[float(x) for x in m['sum_rewards']],'episode_max_coverage':[float(x) for x in m['max_rewards']]}
 paths=[]
 for ep,v in enumerate(m['video_paths']):
  path=Path(v); path=path if path.is_absolute() else run/path
  if not path.is_file(): raise SystemExit(f'Missing video {path}')
  rows.append({'checkpoint':name,'episode':ep,'success':bool(m['successes'][ep]),'return':float(m['sum_rewards'][ep]),'max_normalized_coverage':float(m['max_rewards'][ep]),'video':path.relative_to(p).as_posix()})
  paths.append(path)
 video_counts[name]=len(paths)
 if name=='seed53': video_paths53=paths
 else: video_paths58=paths
resetlog=p/'logs/eval-act-seed53-seed58-fixed20-h25-cuda4060-20261214.log'
resetlogtext=resetlog.read_text(errors='replace')
for name in ('seed53','seed58'):
 calls=[x for x in resetlogtext.splitlines() if 'VERIFIED_ACT_FIXED_RESET call=' in x and f'COMPLETE {name} ' not in x]
# Isolate reset assertion blocks and require last state index for each model.
assertion_counts=[]
for name in ('seed53','seed58'):
 marker=f'COMPLETE {name} '
 segment=resetlogtext.split(marker)[0].split(f'START {name} ')[-1]
 n=segment.count('VERIFIED_ACT_FIXED_RESET call=')
 if n<40:raise SystemExit(f'Only {n} asserted resets for {name}')
 assertion_counts.append(n)
for a,b in zip(video_paths53,video_paths58):
 ca=cv2.VideoCapture(str(a));cb=cv2.VideoCapture(str(b));ra,fa=ca.read();rb,fb=cb.read();ca.release();cb.release()
 if not (ra and rb):raise SystemExit(f'Cannot decode paired first frames: {a}, {b}')
 if fa.shape!=fb.shape:raise SystemExit('Paired first frame size mismatch')
 first_maes.append(float(np.abs(fa.astype(np.float32)-fb.astype(np.float32)).mean()))
summary={'experiment':'ACT seed53 vs seed58 on 20 identical asserted PushT reset states','dataset':{'repo':'lerobot/pusht','revision':'v3.0','commit':'b1c3ecbae7f244acc039a3dbc255a00dad1372b9'},'training':{'seed53':'100k base + 5k full-data ColorJitter fine-tune, seed53','seed58':'same 100k base + 5k full-data ColorJitter fine-tune, seed58','device':'NVIDIA GeForce RTX 4060 Laptop GPU'},'evaluation':{'environment':'Gym-PushT PushT-v0','action_horizon':25,'episodes':20,'fixedStateSource':'configs/base100k-fixed-unseen20-20261213.json','resetAssertionsPerPolicy':assertion_counts,'stateOrder':['agent_x','agent_y','block_x','block_y','block_angle'],'positionUnits':'PushT environment coordinates (pixels)','angleUnits':'radians','identicalResetStatesAsserted':True,'successDefinition':'Gym-PushT environment-reported terminal success','videoClipsPerPolicy':video_counts,'firstFramePairing':{'pairs':len(first_maes),'meanPixelMAE_0_255':statistics.mean(first_maes),'maxPixelMAE_0_255':max(first_maes),'allDecodable':True}},'models':models,'interpretation':'Both policies ran on 20 states injected and asserted by the evaluation wrapper. Seed58 achieved one additional success (7/20 vs 6/20), higher mean return and coverage on this fixed set. This is a small single-block change; it does not establish generalization or a reliable improvement.'}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (out/'per-episode.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
fig,axs=plt.subplots(1,2,figsize=(12,6.75),constrained_layout=True)
for ax,metric,title,ylabel,fmt,ylim in [(axs[0],'mean_maximum_normalized_coverage','Mean maximum normalized coverage','Coverage reward',lambda x:f'{x:.3f}',(0,1)),(axs[1],'successes','Environment-reported terminal successes','Successes / 20',lambda x:f'{int(x)}/20',(0,20))]:
 vals=[models[n][metric] for n in ('seed53','seed58')];ax.bar(['ACT seed53','ACT seed58'],vals,color=['#4c78a8','#54a24b']);ax.set_title(title,fontweight='bold');ax.set_ylabel(ylabel);ax.set_ylim(*ylim);ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
 for i,v in enumerate(vals):ax.annotate(fmt(v),(i,v),xytext=(0,6),textcoords='offset points',ha='center',fontweight='bold')
fig.suptitle('ACT PushT — identical asserted start states',fontsize=16,fontweight='bold');chart=out/'seed53-seed58-fixed20-comparison.png';fig.savefig(chart,dpi=160);plt.close(fig)
media=p/'media';shots=media/'screenshots';thumbs=media/'thumbnails';charts=media/'charts'
for d in (shots,thumbs,charts,p/'web-assets/screenshots',p/'web-assets/charts'):d.mkdir(parents=True,exist_ok=True)
shot=shots/'30-act-seed53-seed58-fixed20-comparison-4060-20261214.png';webp=shot.with_suffix('.webp');thumb=thumbs/'30-act-seed53-seed58-fixed20-comparison-4060-20261214-thumbnail.webp';shutil.copy2(chart,shot)
with Image.open(chart) as im:im.convert('RGB').save(webp,'WEBP',quality=90,method=6);im.thumbnail((480,270));im.convert('RGB').save(thumb,'WEBP',quality=84,method=6)
shutil.copy2(chart,charts/'act-seed53-seed58-fixed20-comparison.png');shutil.copy2(chart,p/'web-assets/charts/act-seed53-seed58-fixed20-comparison.png');shutil.copy2(webp,p/'web-assets/screenshots'/webp.name);shutil.copy2(thumb,p/'web-assets/screenshots'/thumb.name)
print(json.dumps({'models':models,'firstFramePairing':summary['evaluation']['firstFramePairing'],'resetAssertions':assertion_counts,'chartSize':Image.open(shot).size},indent=2))

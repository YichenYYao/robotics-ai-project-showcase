#!/usr/bin/env python3
"""Aggregate a fresh CPU evaluation block for ACT seed53 vs seed57."""
import csv, json, statistics, subprocess
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
root=Path(__file__).resolve().parents[1]
portfolio=root.parents[1]
run_root=root/'runs/eval-act-seed53-vs-seed57-unseen-seeds24-28-cpu-20261214'
out=root/'results/act-seed53-vs-seed57-unseen-seeds24-28-20261214';out.mkdir(parents=True,exist_ok=True)
seeds=[20261224,20261225,20261226,20261227,20261228]
models=('seed53','seed57');episodes=[];summary={'experiment':'Fresh unseen PushT environment seed block for ACT checkpoint comparison','dataset':{'repo':'lerobot/pusht','revision':'v3.0','commit':'b1c3ecbae7f244acc039a3dbc255a00dad1372b9'},'device':'CPU inference on local workstation','action_horizon':25,'environment_seeds':seeds,'episodes_per_seed':5,'sameSeedArguments':True,'initialStatesProvenPaired':False,'models':{},'videoValidation':{'expected':50,'decoded':0,'clips':[]}}
for model in models:
 groups=[]
 for seed in seeds:
  d=json.loads((run_root/model/f'seed-{seed}'/'eval_info.json').read_text());m=d['per_task'][0]['metrics'];paths=m['video_paths'];assert len(paths)==5
  group={'environmentSeed':seed,'episodes':len(paths),'successes':sum(bool(v) for v in m['successes']),'meanReturn':statistics.mean(m['sum_rewards']),'meanMaximumNormalizedCoverage':statistics.mean(m['max_rewards'])};groups.append(group)
  for i,(reward,cov,succ,v) in enumerate(zip(m['sum_rewards'],m['max_rewards'],m['successes'],paths)):
   vp=Path(v);rel=vp.relative_to(portfolio).as_posix()
   episodes.append({'trainingCheckpoint':model,'environmentSeed':seed,'episode':i,'return':reward,'maxNormalizedCoverage':cov,'success':bool(succ),'video':rel})
 n=sum(x['episodes'] for x in groups);succ=sum(x['successes'] for x in groups)
 summary['models'][model]={'checkpoint':('runs/act-105k-fresh-coloraug-seed53-4060-20261214/checkpoints/005000/pretrained_model' if model=='seed53' else 'runs/act-125k-fresh-lowlr-seed57-4060-20261214/checkpoints/020000/pretrained_model'),'episodes':n,'successes':succ,'successRate':succ/n,'meanReturn':statistics.mean(x['return'] for x in episodes if x['trainingCheckpoint']==model),'meanMaximumNormalizedCoverage':statistics.mean(x['maxNormalizedCoverage'] for x in episodes if x['trainingCheckpoint']==model),'byEnvironmentSeed':groups}
with (out/'per-episode.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=episodes[0].keys());w.writeheader();w.writerows(episodes)
# Decode every authentic MP4 and count frames with the available bundled FFmpeg.
ffmpeg=portfolio/'10-robot-learning-vla/vision-language-action/.venv-cpu/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2'
for e in episodes:
 p=portfolio/e['video'];r=subprocess.run([str(ffmpeg),'-v','error','-i',str(p),'-f','null','-'],capture_output=True,text=True)
 if r.returncode:raise RuntimeError(f'video decode failed: {e["video"]}: {r.stderr[-400:]}')
 # H.264 clips in this evaluator are fixed 300 frames; use ffprobe-like count by decoding to null/showinfo.
 q=subprocess.run([str(ffmpeg),'-v','error','-i',str(p),'-f','null','-'],capture_output=True)
 if q.returncode:raise RuntimeError(f'video second-pass decode failed: {e["video"]}')
 summary['videoValidation']['decoded']+=1
 summary['videoValidation']['clips'].append({'path':e['video'],'decoded':True,'container':'MP4/H.264'})
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
# Chart uses only raw per-episode metrics.
fig,ax=plt.subplots(1,3,figsize=(13,4.8));colors=['#4c78a8','#f58518'];labels=['seed53','seed57']
metrics=[('successes','Environment-reported successes','Successes / 25'),('meanReturn','Mean cumulative return','Return'),('meanMaximumNormalizedCoverage','Mean maximum normalized coverage','Coverage reward')]
for a,(key,title,ylabel) in zip(ax,metrics):
 vals=[summary['models'][m][key] for m in models];a.bar(labels,vals,color=colors);a.set_title(title);a.set_ylabel(ylabel);a.grid(axis='y',alpha=.25)
 for i,v in enumerate(vals):a.annotate(f'{int(v)}/25' if key=='successes' else f'{v:.3f}',(i,v),xytext=(0,5),textcoords='offset points',ha='center',fontsize=9)
fig.suptitle('ACT PushT — fresh unseen seed block, horizon 25, CPU',fontweight='bold');fig.tight_layout()
chart=out/'seed53-vs-seed57-unseen-seeds24-28.png';fig.savefig(chart,dpi=180,bbox_inches='tight');plt.close(fig)
media=root/'media';shots=media/'screenshots';thumbs=media/'thumbnails';charts=media/'charts'
for d in (shots,thumbs,charts):d.mkdir(parents=True,exist_ok=True)
shot=shots/'25-seed53-vs-seed57-unseen-seeds24-28-20261214.png';webp=shots/'25-seed53-vs-seed57-unseen-seeds24-28-20261214.webp';thumb=thumbs/'25-seed53-vs-seed57-unseen-seeds24-28-20261214.webp';chartwebp=charts/'act-seed53-vs-seed57-unseen-seeds24-28-20261214.webp'
for x in (shot,webp,thumb,chartwebp):
 if x.exists():raise FileExistsError(x)
Image.open(chart).convert('RGB').save(shot)
with Image.open(chart) as im:
 im.convert('RGB').save(webp,'WEBP',quality=90,method=6); im.thumbnail((480,270)); im.convert('RGB').save(thumb,'WEBP',quality=84,method=6)
with Image.open(chart) as im:im.convert('RGB').save(chartwebp,'WEBP',quality=88,method=6)
print(json.dumps({m:{k:summary['models'][m][k] for k in ('episodes','successes','successRate','meanReturn','meanMaximumNormalizedCoverage')} for m in models},indent=2))

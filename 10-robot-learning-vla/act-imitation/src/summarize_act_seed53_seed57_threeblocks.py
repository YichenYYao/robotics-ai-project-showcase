#!/usr/bin/env python3
"""Aggregate 75 fresh CPU PushT episodes each for ACT seed53 and seed57."""
import csv,json,statistics,subprocess
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
root=Path(__file__).resolve().parents[1];portfolio=root.parents[1]
sets=[('seeds19-23',range(20261219,20261224),'runs'),('seeds24-28',range(20261224,20261229),'pair'),('seeds29-33',range(20261229,20261234),'pair')]
models=('seed53','seed57');allrows=[];groups={m:[] for m in models};byblock={}
for label,seeds,kind in sets:
 byblock[label]={}
 for model in models:
  blockeps=[]
  for seed in seeds:
   if kind=='runs':run=root/'runs'/f'eval-act-{model}-unseen-random-{seed}-5ep-h25-cpu-20261214'
   else:run=root/'runs'/f'eval-act-seed53-vs-seed57-unseen-{label}-cpu-20261214'/model/f'seed-{seed}'
   d=json.loads((run/'eval_info.json').read_text());metrics=d['per_task'][0]['metrics'];assert len(metrics['sum_rewards'])==5
   group={'environmentSeed':seed,'episodes':5,'successes':sum(map(bool,metrics['successes'])),'meanReturn':statistics.mean(metrics['sum_rewards']),'meanMaximumNormalizedCoverage':statistics.mean(metrics['max_rewards'])};blockeps.append(group)
   for i,(ret,cov,succ,v) in enumerate(zip(metrics['sum_rewards'],metrics['max_rewards'],metrics['successes'],metrics['video_paths'])):
    path=Path(v);rel=path.relative_to(portfolio).as_posix();row={'trainingCheckpoint':model,'block':label,'environmentSeed':seed,'episode':i,'return':ret,'maxNormalizedCoverage':cov,'success':bool(succ),'video':rel};allrows.append(row);groups[model].append(row)
  n=sum(g['episodes'] for g in blockeps);ns=sum(g['successes'] for g in blockeps)
  byblock[label][model]={'episodes':n,'successes':ns,'successRate':ns/n,'meanReturn':sum(g['meanReturn']*g['episodes'] for g in blockeps)/n,'meanMaximumNormalizedCoverage':sum(g['meanMaximumNormalizedCoverage']*g['episodes'] for g in blockeps)/n,'bySeed':blockeps}
summary={'experiment':'ACT seed53 vs seed57 across three fresh unseen PushT seed blocks','dataset':{'repo':'lerobot/pusht','revision':'v3.0','commit':'b1c3ecbae7f244acc039a3dbc255a00dad1372b9'},'device':'CPU inference, local system','actionHorizon':25,'episodesPerBlockPerCheckpoint':25,'blockSeedArguments':{k:list(v) for k,v,_ in sets},'sameSeedArgumentsWithinEachBlock':True,'initialStatesProvenPaired':False,'models':{},'blocks':byblock,'videoValidation':{'expected':150,'decoded':0,'clips':[]},'interpretation':'Across these separate unpaired blocks, success counts vary substantially by block. Report only the aggregate descriptive counts; do not treat same seed arguments as paired initial states or claim a causal training improvement.'}
ffmpeg=portfolio/'10-robot-learning-vla/vision-language-action/.venv-cpu/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2'
for model in models:
 rows=groups[model];n=len(rows);s=sum(r['success'] for r in rows)
 summary['models'][model]={'episodes':n,'successes':s,'successRate':s/n,'meanReturn':statistics.mean(r['return'] for r in rows),'meanMaximumNormalizedCoverage':statistics.mean(r['maxNormalizedCoverage'] for r in rows),'perBlock':{b:byblock[b][model] for b,_,_ in sets}}
 for row in rows:
  path=portfolio/row['video'];cp=subprocess.run([str(ffmpeg),'-v','error','-i',str(path),'-f','null','-'],capture_output=True,text=True)
  if cp.returncode:raise RuntimeError(f'failed to decode {row["video"]}: {cp.stderr[-300:]}')
  summary['videoValidation']['decoded']+=1;summary['videoValidation']['clips'].append({'path':row['video'],'decoded':True,'container':'MP4/H.264'})
out=root/'results/act-seed53-vs-seed57-three-unseen-blocks-20261214';out.mkdir(parents=True,exist_ok=True)
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (out/'per-episode.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=allrows[0].keys());w.writeheader();w.writerows(allrows)
fig,ax=plt.subplots(1,3,figsize=(13,4.8));cols=['#4c78a8','#f58518'];labels=['seed53','seed57']
for a,key,title,ylabel in [(ax[0],'successes','Environment-reported successes','Successes / 75'),(ax[1],'meanReturn','Mean cumulative return','Return'),(ax[2],'meanMaximumNormalizedCoverage','Mean maximum normalized coverage','Coverage reward')]:
 vals=[summary['models'][m][key] for m in models];a.bar(labels,vals,color=cols);a.set_title(title);a.set_ylabel(ylabel);a.grid(axis='y',alpha=.25)
 for i,v in enumerate(vals):a.annotate(f'{int(v)}/75' if key=='successes' else f'{v:.3f}',(i,v),xytext=(0,5),textcoords='offset points',ha='center',fontsize=9)
fig.suptitle('ACT PushT — three unseen seed blocks, horizon 25, CPU',fontweight='bold');fig.tight_layout();chart=out/'seed53-vs-seed57-three-blocks.png';fig.savefig(chart,dpi=180,bbox_inches='tight');plt.close(fig)
media=root/'media';shots=media/'screenshots';thumbs=media/'thumbnails';charts=media/'charts'
for d in (shots,thumbs,charts):d.mkdir(parents=True,exist_ok=True)
shot=shots/'26-seed53-vs-seed57-three-blocks-20261214.png';webp=shots/'26-seed53-vs-seed57-three-blocks-20261214.webp';thumb=thumbs/'26-seed53-vs-seed57-three-blocks-20261214.webp';chartwebp=charts/'act-seed53-vs-seed57-three-blocks-20261214.webp'
for x in (shot,webp,thumb,chartwebp):
 if x.exists():raise FileExistsError(x)
Image.open(chart).convert('RGB').save(shot)
with Image.open(chart) as im:
 im.convert('RGB').save(webp,'WEBP',quality=90,method=6);im.thumbnail((480,270));im.convert('RGB').save(thumb,'WEBP',quality=84,method=6)
with Image.open(chart) as im:im.convert('RGB').save(chartwebp,'WEBP',quality=88,method=6)
print(json.dumps({m:{k:summary['models'][m][k] for k in ('episodes','successes','successRate','meanReturn','meanMaximumNormalizedCoverage')} for m in models},indent=2));print('decoded',summary['videoValidation']['decoded'])

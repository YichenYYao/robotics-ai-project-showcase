#!/usr/bin/env python3
"""Compare seed58 ACT against seed53/57 on the same unseen environment seed arguments."""
import csv,json,statistics,shutil
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
p=Path(__file__).resolve().parents[1]
basecsv=p/'results/act-seed53-vs-seed57-unseen-seeds24-28-20261214/per-episode.csv'
root=p/'runs/eval-act-seed58-unseen-seeds24-28-cuda4060-20261214'
out=p/'results/act-seed53-seed57-seed58-unseen-seeds24-28-20261214-retry03'
if out.exists():raise SystemExit(f'Refusing existing output: {out}')
if not all((root/f'seed-{s}'/'eval_info.json').is_file() for s in range(20261224,20261229)):raise SystemExit('Incomplete seed58 evaluation')
out.mkdir(parents=True)
rows=[]
with basecsv.open(newline='') as f:
 for x in csv.DictReader(f):
  rows.append({'checkpoint':x['trainingCheckpoint'],'environment_seed':int(x['environmentSeed']),'episode':int(x['episode']),'return':float(x['return']),'max_normalized_coverage':float(x['maxNormalizedCoverage']),'success':x['success'].lower()=='true','action_horizon':25,'video':x['video']})
for seed in range(20261224,20261229):
 d=json.loads((root/f'seed-{seed}'/'eval_info.json').read_text());m=d['per_task'][0]['metrics']
 for ep,(ret,cov,succ,v) in enumerate(zip(m['sum_rewards'],m['max_rewards'],m['successes'],m['video_paths'])):
  rel=(root.relative_to(p)/f'seed-{seed}'/'videos/pusht_0'/Path(v).name).as_posix()
  rows.append({'checkpoint':'seed58','environment_seed':seed,'episode':ep,'return':float(ret),'max_normalized_coverage':float(cov),'success':bool(succ),'action_horizon':25,'video':rel})
models={}
for name in ('seed53','seed57','seed58'):
 rr=[x for x in rows if x['checkpoint']==name]
 models[name]={'episodes':len(rr),'successes':sum(x['success'] for x in rr),'success_rate':sum(x['success'] for x in rr)/len(rr),'mean_return':statistics.mean(x['return'] for x in rr),'mean_maximum_normalized_coverage':statistics.mean(x['max_normalized_coverage'] for x in rr),'by_environment_seed':[]}
 for seed in range(20261224,20261229):
  q=[x for x in rr if x['environment_seed']==seed]
  models[name]['by_environment_seed'].append({'environment_seed':seed,'episodes':len(q),'successes':sum(x['success'] for x in q),'mean_return':statistics.mean(x['return'] for x in q),'mean_maximum_normalized_coverage':statistics.mean(x['max_normalized_coverage'] for x in q)})
summary={'experiment':'ACT full-data 5,000-step fine-tune seed58 evaluated on the previously used five-seed block','dataset':{'repo':'lerobot/pusht','revision':'v3.0','commit':'b1c3ecbae7f244acc039a3dbc255a00dad1372b9'},'training':{'checkpoint':'100,000-step base checkpoint','steps':5000,'training_seed':58,'device':'local NVIDIA GeForce RTX 4060 Laptop GPU','batch_size':2,'augmentations':'ColorJitter: brightness, contrast, saturation, hue','final_logged_loss':None},'evaluation':{'environment':'Gym-PushT PushT-v0','device':'local NVIDIA GeForce RTX 4060 Laptop GPU','action_horizon':25,'environment_seeds':list(range(20261224,20261229)),'episodes_per_seed':5,'same_seed_arguments':True,'initial_states_proven_paired':False,'success_definition':'Gym-PushT environment-reported terminal success'},'models':models,'interpretation':'Seed58 is a fresh 5,000-step fine-tune from the same 100k base as seed53, evaluated on the same environment seed arguments as seed53 and seed57. The seed arguments were held fixed; exact episode initial-state equivalence has not been asserted. The outcome is descriptive across 25 episodes and does not establish a causal effect of the training seed.'}
log=p/'logs/train-act-full-data-seed58-4060-20261214.log'
if log.is_file():
 import re
 vals=re.findall(r'loss=([0-9.]+)',log.read_text(errors='ignore'))
 if vals:summary['training']['final_logged_loss']=float(vals[-1])
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (out/'per-episode.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
fig,axs=plt.subplots(1,2,figsize=(12,6.75),constrained_layout=True);names=['seed53','seed57','seed58'];colors=['#4c78a8','#f58518','#54a24b']
for ax,metric,title,ylabel,fmt,lim in [(axs[0],'mean_maximum_normalized_coverage','Mean maximum normalized coverage','Coverage reward',lambda v:f'{v:.3f}',(0,1)),(axs[1],'successes','Environment-reported terminal successes','Successes / 25',lambda v:f'{int(v)}/25',(0,25))]:
 vals=[models[x][metric] for x in names];ax.bar(names,vals,color=colors);ax.set_title(title,fontweight='bold');ax.set_ylabel(ylabel);ax.set_ylim(*lim);ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
 for i,v in enumerate(vals):ax.annotate(fmt(v),(i,v),xytext=(0,6),textcoords='offset points',ha='center',fontweight='bold')
fig.suptitle('ACT PushT — seed58 full-data fine-tune review',fontsize=16,fontweight='bold')
chart=out/'seed53-seed57-seed58-comparison.png';fig.savefig(chart,dpi=160);plt.close(fig)
media=p/'media';shots=media/'screenshots';thumbs=media/'thumbnails';charts=media/'charts'
for d in (shots,thumbs,charts,p/'web-assets/screenshots',p/'web-assets/charts'):d.mkdir(parents=True,exist_ok=True)
shot=shots/'29-act-seed58-full-data-unseen-block-comparison-4060-20261214.png';webp=shot.with_suffix('.webp');thumb=thumbs/'29-act-seed58-full-data-unseen-block-comparison-4060-20261214-thumbnail.webp'
shutil.copy2(chart,shot)
with Image.open(chart) as im:
 im.convert('RGB').save(webp,'WEBP',quality=90,method=6);im.thumbnail((480,270));im.convert('RGB').save(thumb,'WEBP',quality=84,method=6)
shutil.copy2(chart,charts/'act-seed58-three-checkpoint-comparison.png');shutil.copy2(chart,p/'web-assets/charts/act-seed58-three-checkpoint-comparison.png');shutil.copy2(webp,p/'web-assets/screenshots'/webp.name);shutil.copy2(thumb,p/'web-assets/screenshots'/thumb.name)
print(json.dumps(models,indent=2))
print('Training final loss:',summary['training']['final_logged_loss'])
print('PNG size:',Image.open(shot).size)

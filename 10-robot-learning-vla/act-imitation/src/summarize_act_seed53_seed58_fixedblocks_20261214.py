#!/usr/bin/env python3
"""Aggregate two asserted fixed-state seed53 vs seed58 ACT evaluations."""
import csv,json,statistics,shutil
from pathlib import Path
import cv2,numpy as np,matplotlib.pyplot as plt
from PIL import Image
p=Path(__file__).resolve().parents[1];out=p/'results/act-seed53-seed58-two-fixedblocks-20261214'
if out.exists():raise SystemExit(f'Refusing existing output: {out}')
blocks={'original20':{'config':'configs/base100k-fixed-unseen20-20261213.json','suffix':'fixed20-h25-cuda4060-20261214'},'new20':{'config':'configs/seed53-seed58-newheldout20-fixedstates-20261214-retry02.json','suffix':'newheldout20-fixed-h25-cuda4060-20261214-retry02'}}
rows=[];blockmetrics={};mae_by_block={};reset_checks={}
for block,meta in blocks.items():
 blockmetrics[block]={};first_maes=[]
 for model in ('seed53','seed58'):
  run=p/f"runs/eval-act-{model}-{meta['suffix']}";info=json.loads((run/'eval_info.json').read_text());m=info['per_task'][0]['metrics']
  if len(m['successes'])!=20:raise SystemExit(f'Expected 20 episodes: {run}')
  videos=[]
  for ep in range(20):
   v=m['video_paths'][ep] if ep<len(m['video_paths']) else ''
   path=Path(v) if v else None
   if path and not path.is_absolute():path=run/path
   if path and not path.is_file():raise SystemExit(f'Missing video {path}')
   rows.append({'block':block,'checkpoint':model,'episode':ep,'success':bool(m['successes'][ep]),'return':float(m['sum_rewards'][ep]),'max_normalized_coverage':float(m['max_rewards'][ep]),'video':path.relative_to(p).as_posix() if path else ''})
   if path:videos.append(path)
  blockmetrics[block][model]={'episodes':20,'successes':sum(bool(x) for x in m['successes']),'success_rate':sum(bool(x) for x in m['successes'])/20,'mean_return':statistics.mean(m['sum_rewards']),'mean_maximum_normalized_coverage':statistics.mean(m['max_rewards'])}
  if len(videos)!=10:raise SystemExit(f'Expected 10 videos, got {len(videos)}')
  if model=='seed53':videos53=videos
  else:videos58=videos
 for a,b in zip(videos53,videos58):
  ca=cv2.VideoCapture(str(a));cb=cv2.VideoCapture(str(b));ra,fa=ca.read();rb,fb=cb.read();ca.release();cb.release()
  if not (ra and rb) or fa.shape!=fb.shape:raise SystemExit('Video first-frame audit failed')
  first_maes.append(float(np.abs(fa.astype(np.float32)-fb.astype(np.float32)).mean()))
 mae_by_block[block]={'pairs':len(first_maes),'meanPixelMAE_0_255':statistics.mean(first_maes),'maxPixelMAE_0_255':max(first_maes),'allDecodable':True}
# Assert the fixed-state wrapper logged 40 reset calls for both checkpoints in both runs.
for block,meta in blocks.items():
 log=p/'logs'/('eval-act-seed53-seed58-fixed20-h25-cuda4060-20261214.log' if block=='original20' else 'eval-act-seed53-seed58-newheldout20-cuda4060-20261214-retry02.log')
 text=log.read_text(errors='replace');reset_checks[block]={}
 for model in ('seed53','seed58'):
  key=f'COMPLETE {model} '
  before=text.split(key)[0]
  start=before.rsplit(f'START {model} ',1)[-1]
  n=start.count('VERIFIED_ACT_FIXED_RESET call=')
  if n<40:raise SystemExit(f'{block}/{model}: only {n} reset assertions')
  reset_checks[block][model]=n
aggregate={}
for model in ('seed53','seed58'):
 q=[r for r in rows if r['checkpoint']==model]
 aggregate[model]={'episodes':len(q),'successes':sum(r['success'] for r in q),'success_rate':sum(r['success'] for r in q)/len(q),'mean_return':statistics.mean(r['return'] for r in q),'mean_maximum_normalized_coverage':statistics.mean(r['max_normalized_coverage'] for r in q)}
summary={'experiment':'ACT seed58 additional 5,000-step full-data fine-tune review across two asserted fixed-state blocks','training':{'source':'100k base checkpoint','seed53':'5,000-step ColorJitter fine-tune from 100k base','seed58':'5,000-step ColorJitter fine-tune from same 100k base','seed58FinalLoggedLoss':0.069,'device':'Local RTX 4060 Laptop GPU','batchSize':2},'evaluation':{'environment':'Gym-PushT PushT-v0','actionHorizon':25,'episodesPerBlockAndPolicy':20,'states':{'original20':'configs/base100k-fixed-unseen20-20261213.json','new20':'configs/seed53-seed58-newheldout20-fixedstates-20261214-retry02.json'},'units':'PushT pixel coordinates; radians','stateAssertionCounts':reset_checks,'firstFrameVideoAudit':mae_by_block,'successDefinition':'Gym-PushT environment-reported terminal success'},'byBlock':blockmetrics,'aggregate':aggregate,'interpretation':'Seed58 produced 7/20 versus seed53 6/20 on the original fixed block, then 4/20 versus 4/20 on a new independent fixed block. Across both blocks it achieved 11/40 versus 10/40; mean return and coverage are included in this summary. The small aggregate difference is not evidence of a reliable training-seed improvement. Both checkpoints demonstrate actual successful simulated pushes, but broad reliability remains unproven.'}
out.mkdir(parents=True);(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (out/'per-episode.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
fig,axs=plt.subplots(1,2,figsize=(12,6.75),constrained_layout=True);groups=['original20','new20','aggregate40'];x=np.arange(len(groups));width=.34
for ax,metric,title,ylabel,fmt,ylim in [(axs[0],'successes','Environment-reported terminal successes','Successes / episodes',lambda x:f'{int(x)}',(0,20)),(axs[1],'mean_maximum_normalized_coverage','Mean maximum normalized coverage','Coverage reward',lambda x:f'{x:.3f}',(0,1))]:
 for i,model in enumerate(('seed53','seed58')):
  vals=[]
  for g in groups:
   d=aggregate[model] if g=='aggregate40' else blockmetrics[g][model]
   vals.append(d[metric])
  bars=ax.bar(x+(i-.5)*width,vals,width,label=model,color=['#4c78a8','#54a24b'][i])
  for b,v in zip(bars,vals):ax.annotate(fmt(v),(b.get_x()+b.get_width()/2,b.get_height()),xytext=(0,5),textcoords='offset points',ha='center',fontsize=9,fontweight='bold')
 ax.set_xticks(x,groups);ax.set_title(title,fontweight='bold');ax.set_ylabel(ylabel);ax.set_ylim(*ylim);ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True);ax.legend(frameon=False)
fig.suptitle('ACT PushT — repeated asserted-state evaluation',fontsize=16,fontweight='bold')
chart=out/'seed53-seed58-two-fixed-blocks.png';fig.savefig(chart,dpi=160);plt.close(fig)
media=p/'media';shots=media/'screenshots';thumbs=media/'thumbnails';charts=media/'charts'
for d in (shots,thumbs,charts,p/'web-assets/screenshots',p/'web-assets/charts'):d.mkdir(parents=True,exist_ok=True)
shot=shots/'31-act-seed53-seed58-two-fixed-blocks-4060-20261214.png';webp=shot.with_suffix('.webp');thumb=thumbs/'31-act-seed53-seed58-two-fixed-blocks-4060-20261214-thumbnail.webp';shutil.copy2(chart,shot)
with Image.open(chart) as im:im.convert('RGB').save(webp,'WEBP',quality=90,method=6);im.thumbnail((480,270));im.convert('RGB').save(thumb,'WEBP',quality=84,method=6)
shutil.copy2(chart,charts/'act-seed53-seed58-two-fixed-blocks.png');shutil.copy2(chart,p/'web-assets/charts/act-seed53-seed58-two-fixed-blocks.png');shutil.copy2(webp,p/'web-assets/screenshots'/webp.name);shutil.copy2(thumb,p/'web-assets/screenshots'/thumb.name)
print(json.dumps({'byBlock':blockmetrics,'aggregate':aggregate,'videoAudit':mae_by_block,'chartSize':Image.open(shot).size},indent=2))

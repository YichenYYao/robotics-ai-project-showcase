#!/usr/bin/env python3
"""Aggregate ACT seed57 continuation against seeds49/51/53 on common unseen PushT seeds."""
import csv,json,statistics
from pathlib import Path
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1];runs=root/'runs';out=root/'results';seed_ids=(20261219,20261220,20261221,20261222,20261223);models=(49,51,53,57);data={};episodes=[]
for model in models:
 data[str(model)]={}
 for envseed in seed_ids:
  if model==57: name=f'eval-act-seed57-unseen-random-{envseed}-5ep-h25-cpu-20261214'
  else: name=f'eval-act-seed{model}-unseen-random-{envseed}-5ep-h25-cpu-20261214'
  path=runs/name/'eval_info.json';d=json.loads(path.read_text());m=d['per_task'][0]['metrics'];n=len(m['sum_rewards']);success_count=sum(bool(x) for x in m['successes'])
  group={'episodes':n,'successes':success_count,'success_rate_percent':100*success_count/n,'mean_return':statistics.mean(m['sum_rewards']),'mean_max_normalized_coverage':statistics.mean(m['max_rewards']),'eval_info':str(path.relative_to(root)),'videos':[]}
  for i,(reward,cov,succ,v) in enumerate(zip(m['sum_rewards'],m['max_rewards'],m['successes'],m['video_paths'])):
   vp=Path(v); rel=str(vp.relative_to(root)) if vp.is_relative_to(root) else str(vp)
   group['videos'].append(rel);episodes.append({'training_seed':model,'environment_seed':envseed,'episode':i,'return':reward,'max_normalized_coverage':cov,'success':bool(succ),'video':rel})
  data[str(model)][str(envseed)]=group
summary={'experiment':'ACT checkpoint continuation; common unseen randomized PushT seeds','dataset':{'repo':'lerobot/pusht','revision':'v3.0','commit':'b1c3ecbae7f244acc039a3dbc255a00dad1372b9'},'device':'CPU inference','action_horizon':25,'environment_seeds':list(seed_ids),'episodes_per_seed':5,'models':{}}
for model in models:
 groups=list(data[str(model)].values());epn=sum(g['episodes'] for g in groups);success=sum(g['successes'] for g in groups)
 summary['models'][f'seed{model}']={'training_seed':model,'episodes':epn,'successes':success,'success_rate_percent':100*success/epn,'mean_return':sum(g['mean_return']*g['episodes'] for g in groups)/epn,'mean_max_normalized_coverage':sum(g['mean_max_normalized_coverage']*g['episodes'] for g in groups)/epn,'by_environment_seed':data[str(model)]}
summary['seed57_training']={'initial_checkpoint':'runs/act-105k-fresh-coloraug-seed53-4060-20261214/checkpoints/005000/pretrained_model','continuation_steps':20000,'total_updates_nominal':125000,'training_seed':57,'batch_size':2,'learning_rate':2e-6,'scheduler':'constant','augmentation':'ColorJitter','last_logged_loss':0.055,'device':'local RTX 4060 Laptop GPU'}
summary['interpretation']='The seed57 continuation is compared on the same 25 held-out episodes as seeds49/51/53. Small seed count and variation mean this is exploratory; environment-reported success is distinct from partial coverage reward.'
outfile=out/'seed49-51-53-57-unseen-seeds19-23-20261214.json';outfile.write_text(json.dumps(summary,indent=2)+'\n')
with (out/'seed57-common-unseen-per-episode.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=episodes[0].keys());w.writeheader();w.writerows(episodes)
fig,ax=plt.subplots(1,2,figsize=(11,4.6));colors=['#4c78a8','#f58518','#54a24b','#b279a2']
for i,model in enumerate(models):
 vals=[data[str(model)][str(seed)]['mean_max_normalized_coverage'] for seed in seed_ids];succ=[data[str(model)][str(seed)]['successes'] for seed in seed_ids]
 ax[0].plot([str(s)[-2:] for s in seed_ids],vals,'o-',label=f'Seed {model}',color=colors[i],lw=1.8)
 ax[1].bar(i,summary['models'][f'seed{model}']['successes'],color=colors[i],width=.62)
ax[0].set_title('Mean maximum normalized coverage by test seed');ax[0].set_ylabel('Coverage reward');ax[0].set_xlabel('Unseen simulator seed (suffix)');ax[0].grid(alpha=.25);ax[0].legend(frameon=False,ncol=2)
ax[1].set_xticks(range(4),[f'Seed {m}' for m in models]);ax[1].set_ylabel('Successes / 25');ax[1].set_ylim(0,25);ax[1].set_title('Environment-reported terminal success');ax[1].grid(axis='y',alpha=.25)
fig.suptitle('ACT PushT unseen-seed comparison — horizon 25, CPU',fontweight='bold');fig.tight_layout();fig.savefig(out/'seed57-common-unseen-comparison.png',dpi=180,bbox_inches='tight');fig.savefig(root/'media/charts/act-seed57-common-unseen-comparison.webp',dpi=150,bbox_inches='tight');plt.close(fig)
print(json.dumps({k:{'successes':v['successes'],'rate':v['success_rate_percent'],'mean_coverage':v['mean_max_normalized_coverage'],'mean_return':v['mean_return']} for k,v in summary['models'].items()},indent=2))

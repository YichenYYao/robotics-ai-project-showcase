#!/usr/bin/env python3
"""Aggregate the same five unseen PushT reset seeds for ACT seed51 at action horizons 25 and 100."""
import csv,json,statistics,math
from pathlib import Path
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/act-seed51-unseen-horizon25-vs100-20261214';OUT.mkdir(parents=True,exist_ok=True)
rows=[]
for h in (25,100):
 for seed in range(20261214,20261219):
  name=f'eval-act-seed51-unseen-random-{seed}-5ep-h{h}-cpu-20261214';p=ROOT/'runs'/name/'eval_info.json';d=json.loads(p.read_text());m=d['per_task'][0]['metrics']
  assert len(m['successes'])==5
  for i,(r,mx,suc) in enumerate(zip(m['sum_rewards'],m['max_rewards'],m['successes'])):
   rows.append({'action_horizon':h,'environment_seed':seed,'episode_index':i,'sum_reward':r,'max_normalized_coverage_reward':mx,'success':bool(suc),'eval_info':str(p.relative_to(ROOT))})
with (OUT/'per-episode.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
by={(x['action_horizon'],x['environment_seed'],x['episode_index']):x for x in rows}
summary={'experiment':'ACT seed51 matched unseen-random PushT action-horizon comparison','date':'2026-12-14','checkpoint':'runs/act-105k-fresh-coloraug-seed51-4060-run09/checkpoints/005000/pretrained_model','device':'CPU','environment_seeds':list(range(20261214,20261219)),'episodes_per_horizon':25,'matched_seed_and_episode_pairing':True,'success_definition':'gym-pusht PushT-v0 terminates successfully when coverage exceeds 0.95; per-episode evaluator success flag used','results':{}}
for h in (25,100):
 v=[x for x in rows if x['action_horizon']==h];summary['results'][str(h)]={'episodes':len(v),'successes':sum(x['success'] for x in v),'success_rate_percent':100*sum(x['success'] for x in v)/len(v),'mean_sum_reward':statistics.mean(x['sum_reward'] for x in v),'mean_max_normalized_coverage_reward':statistics.mean(x['max_normalized_coverage_reward'] for x in v),'successes_by_environment_seed':{str(s):sum(x['success'] for x in v if x['environment_seed']==s) for s in range(20261214,20261219)}}
deltas=[]
for seed in range(20261214,20261219):
 for i in range(5):
  a=by[(25,seed,i)];b=by[(100,seed,i)];deltas.append({'environment_seed':seed,'episode_index':i,'sum_reward_delta_h25_minus_h100':a['sum_reward']-b['sum_reward'],'max_coverage_delta_h25_minus_h100':a['max_normalized_coverage_reward']-b['max_normalized_coverage_reward'],'h25_success':a['success'],'h100_success':b['success']})
with (OUT/'paired-deltas.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=deltas[0].keys());w.writeheader();w.writerows(deltas)
summary['paired_differences']={'mean_sum_reward_delta_h25_minus_h100':statistics.mean(x['sum_reward_delta_h25_minus_h100'] for x in deltas),'mean_max_coverage_delta_h25_minus_h100':statistics.mean(x['max_coverage_delta_h25_minus_h100'] for x in deltas),'episodes_where_h25_reward_higher':sum(x['sum_reward_delta_h25_minus_h100']>0 for x in deltas),'episodes_where_h25_coverage_higher':sum(x['max_coverage_delta_h25_minus_h100']>0 for x in deltas)}
summary['interpretation']='On this 25-episode matched seed block, horizon 25 had higher mean return and peak coverage and four successes, while horizon 100 had none. This remains one fine-tuned checkpoint and a small simulated test block; it is not a reliability or generalization claim.'
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,axs=plt.subplots(1,2,figsize=(12.8,7.2))
colors=['#3677b8','#c77d28']
for i,h in enumerate((25,100)):
 v=[x for x in rows if x['action_horizon']==h];axs[0].boxplot([x['max_normalized_coverage_reward'] for x in v],positions=[i+1],widths=.52,patch_artist=True,boxprops={'facecolor':colors[i],'alpha':.52});axs[1].bar(i+1,sum(x['success'] for x in v),color=colors[i],width=.56)
axs[0].axhline(1,color='#9d3434',linestyle='--',label='success threshold');axs[0].set_xticks([1,2],['25 action steps','100 action steps']);axs[0].set_ylabel('Maximum normalized coverage reward');axs[0].set_title('Peak task coverage');axs[0].legend(frameon=False)
axs[1].set_xticks([1,2],['25 action steps','100 action steps']);axs[1].set_ylim(0,25);axs[1].set_ylabel('Successful episodes / 25');axs[1].set_title('Terminal success')
fig.suptitle('ACT seed51: matched five-seed CPU evaluation',fontweight='bold',fontsize=16);fig.tight_layout();fig.savefig(OUT/'act-seed51-unseen-horizon25-vs100.png',dpi=150,bbox_inches='tight');plt.close(fig)
print(json.dumps(summary,indent=2))

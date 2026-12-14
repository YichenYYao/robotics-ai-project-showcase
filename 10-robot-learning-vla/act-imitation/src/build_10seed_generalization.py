#!/usr/bin/env python3
"""Aggregate actual ACT held-out rollouts over ten simulator seeds per training seed."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
SEEDS=list(range(1000,1010))
old43=json.loads((ROOT/'results/act-105k-fresh-coloraug-3090-guarded-01/metrics.json').read_text())
old44=json.loads((ROOT/'results/act-105k-fresh-coloraug-seed44-4060-guarded-02/metrics.json').read_text())

def old_map(data): return {int(x['seed']):x for x in data['evaluation']['perSeed']}
old={43:old_map(old43),44:old_map(old44)}
records={}
for tr in (43,44):
 per=[]; sums=[]; maxima=[]; successes=[]
 for ev in SEEDS:
  if ev<1005:
   row=old[tr][ev]
   item={'seed':ev,'episodes':8,'successes':int(row['successes']),'meanCumulativeReward':row['meanCumulativeReward'],'meanMaximumCoverageReward':row['meanMaximumCoverageReward'],'source':'fixed-seed evaluation'}
  else:
   f=ROOT/f'runs/eval-act-generalization-train{tr}-test{ev}/eval_info.json'
   data=json.loads(f.read_text()); m=data['per_task'][0]['metrics']; g=data['overall']
   item={'seed':ev,'episodes':len(m['successes']),'successes':sum(m['successes']),'meanCumulativeReward':g['avg_sum_reward'],'meanMaximumCoverageReward':g['avg_max_reward'],'source':'new held-out simulator seed'}
  per.append(item)
  n=item['episodes']; sums.extend([item['meanCumulativeReward']]*n); maxima.extend([item['meanMaximumCoverageReward']]*n); successes.extend([1]*item['successes']+[0]*(n-item['successes']))
 records[str(tr)]={'trainingSeed':tr,'episodes':len(sums),'successes':sum(successes),'successRatePercent':100*float(np.mean(successes)),'meanCumulativeReward':float(np.mean(sums)),'meanMaximumCoverageReward':float(np.mean(maxima)),'perEvaluationSeed':per}
summary={'projectId':'act-imitation','evaluation':'Ten simulator seeds, eight episodes per seed for each of two independently trained ACT checkpoints','dataset':'Gymnasium PushT-v0','evaluationSeeds':SEEDS,'trainingSeeds':records,'interpretation':'The five new evaluation seeds (1005–1009) are held out from the preceding comparison. Results are reported separately and pooled only with the five earlier evaluation seeds for an 80-episode view. Neither partial reward nor coverage is equivalent to the environment success flag.'}
out=ROOT/'results/act-generalization-10seeds'; out.mkdir(parents=True,exist_ok=True)
(out/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
for tr in (43,44):
 rows=records[str(tr)]['perEvaluationSeed']; print(f"train {tr}: {records[str(tr)]['successes']}/{records[str(tr)]['episodes']} success, return {records[str(tr)]['meanCumulativeReward']:.3f}, max {records[str(tr)]['meanMaximumCoverageReward']:.4f}; new seeds 1005-1009 {sum(x['successes'] for x in rows[5:])}/40")

plt.style.use('seaborn-v0_8-whitegrid')
fig,axes=plt.subplots(1,2,figsize=(16,8),dpi=120)
x=np.arange(len(SEEDS)); w=.36
colors={43:'#6f7ce8',44:'#1a9c86'}
for off,tr in [(-w/2,43),(w/2,44)]:
 rows=records[str(tr)]['perEvaluationSeed']
 axes[0].bar(x+off,[r['meanCumulativeReward'] for r in rows],w,label=f'Training seed {tr}',color=colors[tr])
 axes[1].bar(x+off,[r['meanMaximumCoverageReward'] for r in rows],w,label=f'Training seed {tr}',color=colors[tr])
for ax in axes:
 ax.axvline(4.5,color='#666',lw=1,ls='--')
 ax.set_xticks(x,[str(s) for s in SEEDS]); ax.set_xlabel('Held-out simulator seed'); ax.legend(frameon=False)
axes[0].set_title('Mean cumulative reward'); axes[0].set_ylabel('Reward per 8 episodes')
axes[1].set_title('Mean maximum coverage reward'); axes[1].set_ylabel('Normalized coverage reward')
fig.suptitle('ACT PushT — Generalization Across 10 Simulator Seeds',fontsize=19,fontweight='bold')
fig.text(.5,.02,'Dashed line separates original seeds 1000–1004 from new held-out seeds 1005–1009. Task success is reported independently.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.055,1,.93))
chart=ROOT/'media/charts/act-10seeds-generalization.png'; chart.parent.mkdir(parents=True,exist_ok=True); fig.savefig(chart,dpi=135,facecolor='white'); plt.close(fig)
chart_webp=chart.with_suffix('.webp'); Image.open(chart).save(chart_webp,'WEBP',quality=91,method=6)
image=Image.open(chart).convert('RGB').resize((1920,1080),Image.Resampling.LANCZOS)
ss=ROOT/'media/screenshots/09-new-seed-generalization.png'; ss.parent.mkdir(parents=True,exist_ok=True); image.save(ss,optimize=True)
image.save(ss.with_suffix('.webp'),'WEBP',quality=90,method=6)
image.thumbnail((640,360)); thumb=ROOT/'media/thumbnails/09-new-seed-generalization.webp'; thumb.parent.mkdir(parents=True,exist_ok=True); image.save(thumb,'WEBP',quality=84,method=6)
print('saved',out/'metrics.json',chart,ss)

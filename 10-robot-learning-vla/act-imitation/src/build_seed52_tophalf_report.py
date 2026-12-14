#!/usr/bin/env python3
"""Aggregate ACT seed52 top-half PushT training and fixed-state evaluation."""
import csv,json,statistics
from pathlib import Path
import cv2,matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/act-seed52-top-half-fixed20-20261214';OUT.mkdir(parents=True,exist_ok=True)
run=ROOT/'runs/eval-act-top-half-seed52-fixed20-h25-cuda4060-20261214';d=json.loads((run/'eval_info.json').read_text());m=d['per_task'][0]['metrics'];assert len(m['successes'])==20
training_log=ROOT/'logs/train-act-top-half-coloraug-seed52-4060-20261214.log';import re
s=training_log.read_text(errors='ignore');losses=re.findall(r'loss:\s*([0-9.]+)',s);loss=float(losses[-1])
selected=json.loads((ROOT/'configs/pusht-top-half-near-success-episode-selection-seed55-20261214.json').read_text())
rows=[]
for i,(r,mx,suc) in enumerate(zip(m['sum_rewards'],m['max_rewards'],m['successes'])):rows.append({'episode_index':i,'fixed_state_set':'seed49/51 same 20 states; runtime reset assertion','action_horizon':25,'device':'NVIDIA GeForce RTX 4060 Laptop GPU','sum_reward':r,'max_normalized_coverage_reward':mx,'success':bool(suc)})
with (OUT/'per-episode.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def load(path):return json.loads((ROOT/path).read_text())
base=load('results/act-base100k-fixed-unseen20-h25-cuda4060/summary.json')
s49=load('results/act-seed49-4060-fixed20-20261213/summary.json')
s51=load('results/act-seed51-fixed20-h25-20261213/summary.json')
def metrics(tag, episodes, success, reward, cov):return {'checkpoint':tag,'episodes':episodes,'successes':success,'successRatePercent':100*success/episodes,'meanReward':reward,'meanMaximumCoverage':cov}
summary={'projectId':'act-imitation','experiment':'ACT seed52 fine-tune on above-median-return PushT demonstrations','date':'2026-12-14','training':{'startingCheckpoint':'runs/act-100k-cpu-resume-01/checkpoints/100000/pretrained_model','trainingRun':'runs/act-105k-top-half-coloraug-seed52-4060-20261214','device':'NVIDIA GeForce RTX 4060 Laptop GPU','steps':5000,'trainingSeed':52,'batchSize':2,'optimizer':'fresh AdamW','learningRate':5e-6,'augmentation':'ColorJitter, up to three transforms','trainingSeconds':195,'finalLoggedLoss':loss,'memoryGuardLimitMiB':7500,'memoryGuardTriggered':False,'datasetEpisodesSelected':selected['selectedEpisodeCount'],'datasetEpisodesTotal':selected['totalEpisodeCount'],'episodeSelectionCriterion':selected['selectionCriterion'],'thresholdNormalizedMaxReward':selected['threshold'],'selectedStoredSuccessLabels':selected['storedSuccessCountAmongSelected'],'selectedEpisodeIds':'../configs/pusht-top-half-near-success-episode-selection-seed55-20261214.json'},'evaluation':{'task':'PushT-v0','episodes':20,'fixedStateConfig':'configs/seed51-fixed-unseen20-20261213.json','sameRuntimeAssertedStatesAsSeed49AndSeed51':True,'resetAssertions':40,'actionHorizon':25,'device':'NVIDIA GeForce RTX 4060 Laptop GPU','successes':sum(m['successes']),'successRatePercent':100*sum(m['successes'])/20,'meanCumulativeReward':statistics.mean(m['sum_rewards']),'meanMaximumCoverageReward':statistics.mean(m['max_rewards']),'episodeSuccess':list(map(bool,m['successes'])),'episodeRewards':m['sum_rewards'],'episodeMaximumCoverageRewards':m['max_rewards']},'comparisonOnSame20States':{'base100k':metrics('100k base',20,base['successes'],base['meanCumulativeReward'],base['meanMaximumCoverage']),'fullDataSeed49':metrics('seed49 full-data fine-tune',20,s49['evaluation']['successes'],s49['evaluation']['meanCumulativeReward'],s49['evaluation']['meanMaximumCoverage']),'fullDataSeed51':metrics('seed51 full-data fine-tune',20,s51['successes'],s51['meanReward'],s51['meanMaxCoverage']),'topHalfSeed52':metrics('seed52 above-median subset fine-tune',20,sum(m['successes']),statistics.mean(m['sum_rewards']),statistics.mean(m['max_rewards']))},'limitations':['The selected dataset subset has no stored success labels; all 206 pinned episodes fail the official success threshold according to their episode metadata.','Top-half seed52 scored fewer terminal successes than full-data seed49/seed51 on the same 20 fixed initial states; mean peak coverage was similar to seed51.','One training seed and one 20-state block do not establish generalization.','The evaluator emitted 10 videos for 20 episodes; all episode metrics were saved.']}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
vids=[]
for path in m['video_paths']:
 p=Path(path);cap=cv2.VideoCapture(str(p));n=0
 while True:
  ok,_=cap.read()
  if not ok:break
  n+=1
 cap.release();assert n>0;vids.append({'path':str(p.relative_to(ROOT)),'framesDecoded':n,'bytes':p.stat().st_size,'success':None})
assert len(vids)==10
(OUT/'video-validation.json').write_text(json.dumps({'availableVideos':len(vids),'decodedVideos':len(vids),'episodeMetrics':20,'note':'Evaluator saved its first ten episode videos; all 20 metrics were retained.','videos':vids},indent=2)+'\n')
models=summary['comparisonOnSame20States'];names=['Base 100k','Full seed49','Full seed51','Top half seed52'];vals=[models['base100k'],models['fullDataSeed49'],models['fullDataSeed51'],models['topHalfSeed52']]
fig,axs=plt.subplots(1,3,figsize=(14.4,7.2));colors=['#718096','#3677b8','#d17a22','#558b6e']
for i,v in enumerate(vals):
 axs[0].bar(i,v['successes'],color=colors[i]);axs[1].bar(i,v['meanReward'],color=colors[i]);axs[2].bar(i,v['meanMaximumCoverage'],color=colors[i])
for ax,label,title in zip(axs,['Successes / 20','Mean cumulative reward','Mean maximum normalized coverage'],['Terminal success','Cumulative reward','Peak coverage']):ax.set_xticks(range(4),names,rotation=16);ax.set_ylabel(label);ax.set_title(title)
fig.suptitle('ACT full-data vs above-median subset on the same fixed states',fontweight='bold',fontsize=16);fig.tight_layout();fig.savefig(OUT/'act-seed52-tophalf-fixed20-comparison.png',dpi=150,bbox_inches='tight');plt.close(fig)
print(json.dumps({'training':summary['training'],'evaluation':summary['evaluation'],'comparison':summary['comparisonOnSame20States'],'videosDecoded':len(vids)},indent=2))

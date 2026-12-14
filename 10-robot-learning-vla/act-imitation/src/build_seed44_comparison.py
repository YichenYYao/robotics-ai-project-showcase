#!/usr/bin/env python3
"""Summarize authentic seed-44 ACT evaluation and plot it against seed 43."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [1000, 1001, 1002, 1003, 1004]
run = 'act-105k-fresh-coloraug-seed44-4060-guarded-02'
train_log = ROOT / 'logs/train-act-105k-fresh-coloraug-seed44-4060.log'
train_metrics = ROOT / 'results/act-105k-fresh-coloraug-seed44-4060-guarded-02/metrics.json'
base_metrics = json.loads((ROOT / 'results/act-105k-fresh-coloraug-3090-guarded-01/metrics.json').read_text())
per_seed = []
all_returns, all_maxima, all_success = [], [], []
for seed in SEEDS:
    path = ROOT / f'runs/eval-act-105k-fresh-coloraug-seed44-4060-seed-{seed}/eval_info.json'
    data = json.loads(path.read_text())
    group = data['overall']
    returns = data['per_task'][0]['metrics']['sum_rewards']
    maxima = data['per_task'][0]['metrics']['max_rewards']
    successes = data['per_task'][0]['metrics']['successes']
    assert len(returns) == len(maxima) == len(successes) == 8
    per_seed.append({'seed': seed, 'episodes': 8, 'successes': int(sum(successes)), 'meanCumulativeReward': group['avg_sum_reward'], 'meanMaximumCoverageReward': group['avg_max_reward'], 'evaluationSeconds': group['eval_s']})
    all_returns.extend(returns); all_maxima.extend(maxima); all_success.extend(successes)
text = train_log.read_text(errors='replace')
# Last step summary emitted by LeRobot in its actual training log.
import re
matches = re.findall(r'step:5K .*? loss:([0-9.]+)', text)
if not matches:
    matches = re.findall(r'loss:([0-9.]+)', text)
summary = {
    'projectId': 'act-imitation', 'experiment': 'ACT 5k fresh-optimizer color-only augmentation, independent training seed 44',
    'run': run, 'checkpoint': f'runs/{run}/checkpoints/005000/pretrained_model',
    'execution': {'device': 'NVIDIA GeForce RTX 4060 Laptop GPU (8 GiB)', 'trainingSeed': 44, 'steps': 5000, 'batchSize': 2, 'optimizer': 'fresh AdamW', 'learningRate': 5e-6, 'augmentation': 'brightness/contrast/saturation/hue color jitter only', 'videoBackend': 'PyAV', 'torch': '2.10.0+cu128', 'torchvision': '0.25.0+cu128'},
    'training': {'durationSeconds': 200, 'finalLoggedLoss': float(matches[-1]) if matches else None, 'watchdogLimitMiB': 7000, 'watchdogTriggered': False},
    'evaluation': {'device': 'CPU', 'seeds': SEEDS, 'episodesPerSeed': 8, 'episodes': len(all_returns), 'successes': int(sum(all_success)), 'successRatePercent': 100*float(np.mean(all_success)), 'meanCumulativeReward': float(np.mean(all_returns)), 'meanMaximumCoverageReward': float(np.mean(all_maxima)), 'perSeed': per_seed},
    'comparison': {'seed43': {'trainingSeed': 43, 'episodes': 40, 'successes': base_metrics['evaluation']['successes'], 'successRatePercent': base_metrics['evaluation']['successRatePercent'], 'meanCumulativeReward': base_metrics['evaluation']['meanCumulativeReward'], 'meanMaximumCoverageReward': base_metrics['evaluation']['meanMaximumCoverageReward']}, 'seed44': {'trainingSeed': 44, 'episodes': len(all_returns), 'successes': int(sum(all_success)), 'successRatePercent': 100*float(np.mean(all_success)), 'meanCumulativeReward': float(np.mean(all_returns)), 'meanMaximumCoverageReward': float(np.mean(all_maxima))}},
    'interpretation': 'A second independent training seed is evaluated on the same five fixed simulator seeds. Compare aggregates and per-seed outcomes; these 40 episodes do not establish broad generalization. Task success is reported separately from partial coverage and cumulative reward.'
}
train_metrics.parent.mkdir(parents=True, exist_ok=True)
train_metrics.write_text(json.dumps(summary, indent=2)+'\n')

plt.style.use('seaborn-v0_8-whitegrid')
fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=120)
labels = [str(x) for x in SEEDS]
x = np.arange(len(SEEDS)); w=.36
s43 = base_metrics['evaluation']['perSeed']
s44 = per_seed
axes[0].bar(x-w/2,[q['meanCumulativeReward'] for q in s43],w,label='Training seed 43',color='#6f7ce8')
axes[0].bar(x+w/2,[q['meanCumulativeReward'] for q in s44],w,label='Training seed 44',color='#1a9c86')
axes[0].set_title('Mean cumulative reward'); axes[0].set_ylabel('Reward (8 episodes / evaluation seed)'); axes[0].set_xticks(x,labels); axes[0].legend(frameon=False)
axes[1].bar(x-w/2,[q['meanMaximumCoverageReward'] for q in s43],w,label='Training seed 43',color='#6f7ce8')
axes[1].bar(x+w/2,[q['meanMaximumCoverageReward'] for q in s44],w,label='Training seed 44',color='#1a9c86')
axes[1].set_title('Mean maximum coverage reward'); axes[1].set_ylabel('Normalized coverage reward'); axes[1].set_xticks(x,labels); axes[1].legend(frameon=False)
for ax in axes: ax.set_xlabel('Held-out simulator seed')
fig.suptitle('ACT PushT — Independent 5k Fine-tunes',fontsize=19,fontweight='bold')
fig.text(.5,.025,f"Training seeds 43 vs 44 · 40 held-out episodes each · successes: {summary['comparison']['seed43']['successes']}/40 vs {summary['comparison']['seed44']['successes']}/40 · partial reward is not task success",ha='center',fontsize=10)
fig.tight_layout(rect=(0,.06,1,.93))
chart=ROOT/'media/charts/act-seed43-vs-seed44-coloraug.png'; chart.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(chart,dpi=135,facecolor='white'); plt.close(fig)
image=Image.open(chart).convert('RGB').resize((1920,1080),Image.Resampling.LANCZOS)
screenshot=ROOT/'media/screenshots/08-seed44-independent-training.png'; screenshot.parent.mkdir(parents=True,exist_ok=True)
image.save(screenshot,optimize=True)
webp=chart.with_suffix('.webp'); Image.open(chart).save(webp,'WEBP',quality=91,method=6)
ss_webp=screenshot.with_suffix('.webp'); image.save(ss_webp,'WEBP',quality=90,method=6)
thumb=ROOT/'media/thumbnails/08-seed44-independent-training.webp'; thumb.parent.mkdir(parents=True,exist_ok=True)
image.thumbnail((640,360)); image.save(thumb,'WEBP',quality=84,method=6)
print(json.dumps({'metrics':str(train_metrics),'screenshot':str(screenshot),'chart':str(chart),'episodes':len(all_returns),'successes':int(sum(all_success)),'meanCumulativeReward':summary['evaluation']['meanCumulativeReward'],'meanMaximumCoverageReward':summary['evaluation']['meanMaximumCoverageReward']},indent=2))

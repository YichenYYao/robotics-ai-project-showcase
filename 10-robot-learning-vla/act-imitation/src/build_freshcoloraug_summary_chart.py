#!/usr/bin/env python3
"""Render the 2026-12-11 ACT run's real five-seed evaluation metrics."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[1]
metrics=json.loads((root/'results/act-105k-fresh-coloraug-3090-guarded-01/metrics.json').read_text())
seeds=metrics['evaluation']['perSeed']
labels=[str(x['seed']) for x in seeds]
success=[x['successes'] for x in seeds]
rewards=[x['meanCumulativeReward'] for x in seeds]
fig,ax=plt.subplots(1,2,figsize=(19.2,10.8),dpi=100,facecolor='#101821')
fig.suptitle('ACT PushT Evaluation — Fresh Optimizer + Color Augmentation',color='white',fontsize=25,fontweight='bold',y=.96)
for a in ax:
 a.set_facecolor('#182431'); a.tick_params(colors='#dce6ef',labelsize=12); a.spines[:].set_color('#344554');a.grid(axis='y',color='#334452',alpha=.65)
ax[0].bar(labels,success,color=['#55d6a5' if v else '#e5a447' for v in success],width=.62)
ax[0].set_title('Successful episodes (8 per seed)',color='white',fontsize=17,pad=15);ax[0].set_ylim(0,8);ax[0].set_ylabel('Successes',color='#dce6ef')
for i,v in enumerate(success):ax[0].text(i,v+.18,f'{v}/8',ha='center',color='white',fontsize=13)
ax[1].bar(labels,rewards,color='#58a6ff',width=.62)
ax[1].axhline(metrics['comparisons']['baseline100k']['meanCumulativeReward'],color='#f3a847',ls='--',lw=2,label='100k baseline mean: 41.44')
ax[1].axhline(metrics['comparisons']['continuation105kBatch8']['meanCumulativeReward'],color='#da7bfc',ls=':',lw=2,label='105k batch-8 mean: 27.36')
ax[1].set_title('Mean cumulative reward by seed',color='white',fontsize=17,pad=15);ax[1].set_ylabel('Cumulative reward',color='#dce6ef');ax[1].legend(frameon=False,labelcolor='white',loc='upper right')
for i,v in enumerate(rewards):ax[1].text(i,v+1,f'{v:.1f}',ha='center',color='white',fontsize=12)
fig.text(.5,.04,'40 held-out CPU simulation episodes • 4/40 successes (10%) • 5 fixed seeds • higher reward is better',ha='center',color='#b8c7d5',fontsize=14)
fig.tight_layout(rect=[0,.09,1,.91])
out=root/'media/screenshots/07-105k-fresh-coloraug-evaluation.png';fig.savefig(out,bbox_inches='tight',facecolor=fig.get_facecolor())
try:
 from PIL import Image
 im=Image.open(out);im.save(out.with_suffix('.webp'),quality=88,method=6)
 thumb=root/'media/thumbnails/07-105k-fresh-coloraug-evaluation.webp';thumb.parent.mkdir(parents=True,exist_ok=True); im.thumbnail((480,270)); im.save(thumb,quality=82,method=6)
except Exception as e: print('webp conversion unavailable:',e)
print(out)

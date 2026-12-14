#!/usr/bin/env python3
"""Re-render ACT comparison charts as 1920x1080 source-derived visuals."""
import json, shutil
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
root=Path(__file__).resolve().parents[1]
def bars(ax,vals,labels,title,xlabel,fmt,xlim):
 colors=['#4c78a8','#f58518'];ys=[0,1]
 ax.barh(ys,vals,color=colors,height=.55);ax.set_yticks(ys,labels);ax.invert_yaxis();ax.set_title(title,loc='left',fontsize=12,fontweight='bold');ax.set_xlabel(xlabel);ax.set_xlim(*xlim);ax.grid(axis='x',alpha=.25);ax.set_axisbelow(True)
 for y,v in zip(ys,vals):ax.annotate(fmt(v),(v,y),xytext=(6,0),textcoords='offset points',va='center',fontsize=10,fontweight='bold')
def render(summary_path,chart_path,title,block=False):
 d=json.loads(summary_path.read_text())
 if block:
  vals=d['models'];keys=('seed53','seed57');success=[vals[k]['successes'] for k in keys];ret=[vals[k]['meanReturn'] for k in keys];cov=[vals[k]['meanMaximumNormalizedCoverage'] for k in keys];den=75
 else:
  vals=d['models'];keys=('seed53','seed57');success=[vals[k]['successes'] for k in keys];ret=[vals[k]['meanReturn'] for k in keys];cov=[vals[k]['meanMaximumNormalizedCoverage'] for k in keys];den=25
 fig,axes=plt.subplots(3,1,figsize=(12,6.75),constrained_layout=True)
 bars(axes[0],success,['Seed 53','Seed 57'],'Environment-reported terminal successes',f'Successes out of {den}',lambda v:f'{int(v)}/{den}',(0,den))
 bars(axes[1],ret,['Seed 53','Seed 57'],'Mean cumulative return','Return',lambda v:f'{v:.3f}',(0,max(ret)*1.22))
 bars(axes[2],cov,['Seed 53','Seed 57'],'Mean maximum normalized coverage','Coverage reward',lambda v:f'{v:.3f}',(0,1))
 fig.suptitle(title,fontsize=16,fontweight='bold');fig.savefig(chart_path,dpi=160);plt.close(fig)
render(root/'results/act-seed53-vs-seed57-unseen-seeds24-28-20261214/summary.json',root/'results/act-seed53-vs-seed57-unseen-seeds24-28-20261214/seed53-vs-seed57-unseen-seeds24-28.png','ACT PushT — fresh unseen seed block, horizon 25, CPU')
render(root/'results/act-seed53-vs-seed57-three-unseen-blocks-20261214/summary.json',root/'results/act-seed53-vs-seed57-three-unseen-blocks-20261214/seed53-vs-seed57-three-blocks.png','ACT PushT — three unseen seed blocks, horizon 25, CPU',True)
# Regenerate each registered PNG/WebP/thumbnail from the measured chart.
for base,chart in [('25-seed53-vs-seed57-unseen-seeds24-28-20261214',root/'results/act-seed53-vs-seed57-unseen-seeds24-28-20261214/seed53-vs-seed57-unseen-seeds24-28.png'),('26-seed53-vs-seed57-three-blocks-20261214',root/'results/act-seed53-vs-seed57-three-unseen-blocks-20261214/seed53-vs-seed57-three-blocks.png')]:
 shot=root/'media/screenshots'/f'{base}.png';webp=root/'media/screenshots'/f'{base}.webp';thumb=root/'media/thumbnails'/f'{base}.webp'
 Image.open(chart).convert('RGB').save(shot)
 with Image.open(chart) as im:im.convert('RGB').save(webp,'WEBP',quality=90,method=6);im.thumbnail((480,270));im.convert('RGB').save(thumb,'WEBP',quality=84,method=6)
 chartwebp=root/'media/charts'/('act-seed53-vs-seed57-unseen-seeds24-28-20261214.webp' if base.startswith('25-') else 'act-seed53-vs-seed57-three-blocks-20261214.webp')
 with Image.open(chart) as im:im.convert('RGB').save(chartwebp,'WEBP',quality=88,method=6)
 wa=root/'web-assets';
 for rel,src in [(f'screenshots/{base}.png',shot),(f'screenshots/{base}.webp',webp),(f'screenshots/{base}.webp',webp),(f'screenshots/{base}-thumbnail.webp',thumb),(f'charts/{chart.name}',chart),(f'charts/{chartwebp.name}',chartwebp)]:
  dst=wa/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
# Update the exported combined package visuals and inventory.
portfolio=root.parents[1];pkg=portfolio/'Robotics-AI-Web-Export/10-robot-learning-vla/act-imitation/seed53-vs-seed57-three-blocks-20261214'
for src,dst in [(root/'results/act-seed53-vs-seed57-three-unseen-blocks-20261214/seed53-vs-seed57-three-blocks.png',pkg/'charts/three-blocks.png'),(root/'media/charts/act-seed53-vs-seed57-three-blocks-20261214.webp',pkg/'charts/three-blocks.webp'),(root/'media/screenshots/26-seed53-vs-seed57-three-blocks-20261214.png',pkg/'screenshots/three-blocks.png'),(root/'media/screenshots/26-seed53-vs-seed57-three-blocks-20261214.webp',pkg/'screenshots/three-blocks.webp'),(root/'media/thumbnails/26-seed53-vs-seed57-three-blocks-20261214.webp',pkg/'screenshots/three-blocks-thumbnail.webp')]:shutil.copy2(src,dst)
print('ACT 16:9 charts regenerated')

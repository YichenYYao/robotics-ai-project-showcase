#!/usr/bin/env python3
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

r=Path(__file__).resolve().parents[1]
m=json.loads((r/'metrics.json').read_text())
out=r/'media/charts'; out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','axes.titleweight':'bold','font.size':13})
fig,axs=plt.subplots(1,2,figsize=(16,9),dpi=120,gridspec_kw={'width_ratios':[1.15,1]})
fig.patch.set_facecolor('#0b1220')
for ax in axs:
    ax.set_facecolor('#111c2e'); ax.tick_params(colors='#dbe7f3'); ax.spines[:].set_color('#43546b'); ax.grid(axis='y',alpha=.2,color='#dbe7f3')
scores=m['proposal_scores']; bars=axs[0].bar([f'Proposal {i+1}' for i in range(len(scores))],scores,color=['#45d6a5','#70b7ff','#f6a45d'])
axs[0].set_ylim(0,1); axs[0].set_ylabel('Model proposal score',color='#dbe7f3'); axs[0].set_title('Prompt-conditioned mask proposals',color='white',loc='left')
for b,v in zip(bars,scores): axs[0].text(b.get_x()+b.get_width()/2,v+.025,f'{v:.3f}',ha='center',color='white',weight='bold')
timings=[m['image_embedding_seconds']*1000,m['positive_only_inference_seconds']*1000,m['prompt_inference_seconds']*1000]
labels=['Image encode','Positive only','Positive + negative']
bars=axs[1].barh(labels,timings,color=['#70b7ff','#45d6a5','#f6a45d']); axs[1].invert_yaxis(); axs[1].set_xlabel('Measured time (ms)',color='#dbe7f3'); axs[1].set_title('Measured inference time',color='white',loc='left')
for b,v in zip(bars,timings): axs[1].text(v+2,b.get_y()+b.get_height()/2,f'{v:.1f} ms',va='center',color='white',weight='bold')
fig.suptitle('SAM 2.1 Hiera Base+ · one CARLA camera frame',x=.07,y=.98,ha='left',fontsize=20,color='white',weight='bold')
fig.text(.07,.035,'GPU: RTX 3090 · peak allocated 806.6 MiB · score is model ranking output, not ground-truth accuracy.',color='#b8c9db',fontsize=11)
fig.tight_layout(rect=[.04,.07,.98,.93]); fig.savefig(out/'inference-performance.png',facecolor=fig.get_facecolor()); plt.close(fig)

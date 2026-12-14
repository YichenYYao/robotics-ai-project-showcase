#!/usr/bin/env python3
"""Compare measured turn yaw and uprightness from saved Go2 run CSVs."""
from pathlib import Path
import csv, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHARTS = ROOT / "media/charts"
CHARTS.mkdir(parents=True, exist_ok=True)

trials = [
    ("long 3.36 s", "yaw-calibration-02"),
    ("short 0.4 s\nstart 3.6", "yaw-shortturn-p3-start36"),
    ("short 0.4 s\nstart 5.04", "yaw-shortturn-p3-t04"),
    ("short 0.4 s\nstart 6.6", "yaw-shortturn-p3-start66"),
]
stats=[]
for label, run in trials:
    rows=list(csv.DictReader((RESULTS/run/"trajectory.csv").open()))
    turn=[r for r in rows if r["phase"]=="trot_turn_left"]
    yaw=np.unwrap(np.array([float(r["yaw_rad"]) for r in rows]))
    start=rows.index(turn[0]); end=rows.index(turn[-1])
    roll=[]
    for r in rows:
        w,x,y,z=[float(r[f"quat_{q}"]) for q in ("w","x","y","z")]
        roll.append(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
    stats.append({'label':label,'run':run,'turn_yaw_change_rad':float(yaw[end]-yaw[start]),'min_base_height_m':min(float(r['base_z_m']) for r in rows),'max_abs_roll_rad':float(np.max(np.abs(roll)))})

fig,(a,b)=plt.subplots(1,2,figsize=(14,6.5),dpi=150)
fig.patch.set_facecolor('#101722')
for ax in (a,b):
    ax.set_facecolor('#101722'); ax.tick_params(colors='#c5d1e0'); ax.grid(axis='y',alpha=.2,color='#aab7c8')
    for s in ax.spines.values(): s.set_color('#344255')
x=np.arange(len(stats)); labels=[s['label'] for s in stats]
a.bar(x,[s['turn_yaw_change_rad'] for s in stats],color=['#ff9c74','#70e0a3','#70e0a3','#55c2ff'])
a.axhline(0,color='#f0f3f8',lw=1); a.set_xticks(x,labels); a.set_ylabel('Yaw change during commanded turn (rad)',color='#c5d1e0'); a.set_title('Turn response',color='#e8eef8')
b.bar(x,[s['min_base_height_m'] for s in stats],color=['#ff9c74','#70e0a3','#70e0a3','#55c2ff'])
b.axhline(.2,color='#f6b44b',ls='--',label='upright screening floor 0.20 m'); b.set_xticks(x,labels); b.set_ylabel('Minimum base height over 12 s (m)',color='#c5d1e0'); b.set_title('Body stability',color='#e8eef8'); b.legend(facecolor='#101722',labelcolor='#e8eef8')
fig.suptitle('MuJoCo Go2: shortening the open-loop turn pulse',color='#e8eef8',fontsize=20)
fig.text(.5,.015,'Actual telemetry from 12 s MuJoCo CPU runs. The random seed is not used by this deterministic controller.',ha='center',color='#aab7c8',fontsize=9)
fig.tight_layout(rect=[0,.05,1,.93]); out=CHARTS/'08-short-turn-calibration.png'; fig.savefig(out,facecolor=fig.get_facecolor()); plt.close(fig)
from PIL import Image
im=Image.open(out).convert('RGB'); im.save(out.with_suffix('.webp'),quality=88,method=6); im.thumbnail((480,270)); im.save(ROOT/'media/thumbnails/08-short-turn-calibration.webp',quality=84,method=6)
summary={'project':'MuJoCo Go2 short-turn pulse calibration','coordinateFrame':'MuJoCo world +X forward, +Y left, +Z up','units':{'time':'s','length':'m','angle':'rad'},'quaternionOrder':'WXYZ','stabilityScreen':{'minimumBaseHeight_m':0.2,'maximumAbsRoll_rad':0.8},'trials':stats}
(RESULTS/'short-turn-calibration-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))

#!/usr/bin/env python3
"""Aggregate the paired 80-episode, no-image-augmentation ACT evaluation."""
import json, glob
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import cv2
ROOT=Path(__file__).resolve().parents[1]
seeds=list(range(1000,1010))
result_dir=ROOT/'results/act-noaug-generalization-10seeds'
result_dir.mkdir(parents=True,exist_ok=True)
rows=[]; video_files=0; video_errors=[]; frame_counts=[]
for seed in seeds:
    run=ROOT/f'runs/eval-act-noaug-seed45-seed{seed}'
    status=ROOT/f'logs/eval-act-noaug-seed45-seed{seed}.exit'
    assert status.is_file() and status.read_text().strip()=='0', f'Failed or missing eval seed {seed}'
    info=json.loads((run/'eval_info.json').read_text())
    met=info['per_task'][0]['metrics']; over=info['overall']
    succ=sum(bool(x) for x in met['successes'])
    rows.append({'seed':seed,'episodes':over['n_episodes'],'successes':succ,'successRatePercent':100*succ/over['n_episodes'],'meanCumulativeReward':over['avg_sum_reward'],'meanMaximumCoverageReward':over['avg_max_reward'],'episodeSuccesses':[bool(x) for x in met['successes']]})
    clips=sorted(glob.glob(str(run/'videos/pusht_0/*.mp4')))
    assert len(clips)==8, f'Expected 8 saved videos for seed {seed}, got {len(clips)}'
    for idx,clip in enumerate(clips):
        cap=cv2.VideoCapture(clip)
        if not cap.isOpened(): video_errors.append({'path':str(Path(clip).relative_to(ROOT)),'error':'open failed'}); continue
        n=0
        while True:
            ok,frame=cap.read()
            if not ok: break
            n+=1
        fps=cap.get(cv2.CAP_PROP_FPS); wh=(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))); fourcc=int(cap.get(cv2.CAP_PROP_FOURCC)); cap.release()
        codec=''.join(chr((fourcc>>(8*i))&255) for i in range(4))
        video_files+=1; frame_counts.append(n)
        expected_success=bool(met['successes'][idx])
        expected_frames=168 if expected_success else 300
        if (n!=expected_frames or fps!=10 or wh!=(384,384) or codec not in ('avc1','h264')):
            video_errors.append({'path':str(Path(clip).relative_to(ROOT)),'frames':n,'expectedFrames':expected_frames,'fps':fps,'resolution':wh,'codec':codec})
assert video_files==80 and not video_errors, f'Video validation failed: {video_files} clips, {video_errors[:3]}'
baseline=json.loads((ROOT/'results/act-generalization-10seeds/metrics.json').read_text())
models={}
for training_seed in (43,44):
    ref=baseline['trainingSeeds'][str(training_seed)]
    models[str(training_seed)]={'trainingSeed':training_seed,'augmentation':'color jitter','episodes':80,'successes':ref['successes'],'successRatePercent':100*ref['successes']/80,'meanCumulativeReward':ref['meanCumulativeReward'],'meanMaximumCoverageReward':ref['meanMaximumCoverageReward'],'perEvaluationSeed':[{'seed':x['seed'],'successes':x['successes'],'meanCumulativeReward':x['meanCumulativeReward'],'meanMaximumCoverageReward':x['meanMaximumCoverageReward']} for x in ref['perEvaluationSeed']]}
for row in rows:
    base43=next(x for x in models['43']['perEvaluationSeed'] if x['seed']==row['seed'])
    base44=next(x for x in models['44']['perEvaluationSeed'] if x['seed']==row['seed'])
    row['colorAugmentationSeed43']=base43
    row['colorAugmentationSeed44']=base44
success=sum(x['successes'] for x in rows)
models['45']={'trainingSeed':45,'augmentation':'disabled','episodes':80,'successes':success,'successRatePercent':100*success/80,'meanCumulativeReward':sum(x['meanCumulativeReward'] for x in rows)/10,'meanMaximumCoverageReward':sum(x['meanMaximumCoverageReward'] for x in rows)/10,'perEvaluationSeed':rows}
doc={'projectId':'act-imitation','experiment':'Fresh-optimizer 5,000-step ACT fine-tune from the 100,000-step checkpoint with all dataset image transforms disabled','dataset':'lerobot/pusht v3.0 pinned commit b1c3ecbae7f244acc039a3dbc255a00dad1372b9; Gymnasium PushT-v0 evaluation','training':{'runDirectory':'runs/act-105k-fresh-noaug-seed45-4060-guarded-03','trainingSeed':45,'steps':5000,'durationSecondsApprox':198,'batchSize':2,'optimizer':'fresh AdamW','learningRate':5e-6,'device':'NVIDIA GeForce RTX 4060 Laptop GPU (8 GiB)','finalLoggedLoss':0.059,'imageAugmentation':'disabled','wholeCardMemoryGuardMiB':7000,'guardTriggered':False,'config':'configs/train-5000-fresh-noaug-seed45-4060-run03.json','log':'logs/train-act-105k-fresh-noaug-seed45-4060.log'},'evaluation':{'device':'CPU','seeds':seeds,'episodesPerSeed':8,'episodes':80,'successes':success,'successRatePercent':100*success/80,'meanCumulativeReward':models['45']['meanCumulativeReward'],'meanMaximumCoverageReward':models['45']['meanMaximumCoverageReward'],'perSeed':rows},'comparison':{'seed43ColorAug':models['43'],'seed44ColorAug':models['44'],'seed45NoAug':models['45']},'curatedDemoVideo':{'path':'media/demo-noaug-seed45-three-successes.mp4','sourceEpisodes':['runs/eval-act-noaug-seed45-seed1000/videos/pusht_0/eval_episode_2.mp4','runs/eval-act-noaug-seed45-seed1001/videos/pusht_0/eval_episode_1.mp4','runs/eval-act-noaug-seed45-seed1002/videos/pusht_0/eval_episode_0.mp4'],'assembly':'Three complete successful episodes concatenated in seed order; no speed change, frame interpolation, or added actions','codec':'H.264 avc1','frameRateHz':10,'frames':504,'durationSeconds':50.4,'resolution':[384,384]},'videoVerification':{'checked':True,'count':video_files,'codec':'H.264','frameRateHz':10,'resolution':[384,384],'fullHorizonClips':frame_counts.count(300),'earlyTerminalSuccessClips':frame_counts.count(168),'decodeErrors':0,'method':'OpenCV read every frame in each saved evaluator MP4; successful PushT episodes terminate at frame 168 and unsuccessful episodes reach the 300-frame horizon'},'interpretation':'No augmentation produced 3/80 successes, compared with color-jitter seed 43 at 4/80 and color-jitter seed 44 at 0/80 on the same ten simulator seeds. Its mean cumulative reward (33.740) exceeded seed 43 (30.389) but was below seed 44 (50.688); maximum coverage (0.3809) was close to seed 43 (0.3840) and below seed 44 (0.5424). Successes occurred only on seeds 1000–1002. This is one training seed and does not establish reliability or a general augmentation benefit.'}
(result_dir/'metrics.json').write_text(json.dumps(doc,indent=2)+'\n')
train_metrics={'projectId':'act-imitation','experiment':doc['experiment'],'run':doc['training']['runDirectory'],'checkpoint':'runs/act-105k-fresh-noaug-seed45-4060-guarded-03/checkpoints/005000/pretrained_model','execution':{k:doc['training'][k] for k in ['trainingSeed','steps','durationSecondsApprox','batchSize','optimizer','learningRate','device','imageAugmentation','config']},'training':{'finalLoggedLoss':0.059,'watchdogLimitMiB':7000,'watchdogTriggered':False},'evaluation':{'device':'CPU','seeds':seeds,'episodes':80,'successes':success,'successRatePercent':100*success/80,'meanCumulativeReward':models['45']['meanCumulativeReward'],'meanMaximumCoverageReward':models['45']['meanMaximumCoverageReward'],'metricsPath':'results/act-noaug-generalization-10seeds/metrics.json'},'interpretation':doc['interpretation']}
train_dir=ROOT/'results/act-noaug-seed45-4060-guarded-03'; train_dir.mkdir(parents=True,exist_ok=True); (train_dir/'metrics.json').write_text(json.dumps(train_metrics,indent=2)+'\n')
with (result_dir/'per-seed-comparison.csv').open('w') as f:
    f.write('seed,seed43_coloraug_successes,seed43_mean_sum_reward,seed43_mean_max_coverage,seed44_coloraug_successes,seed44_mean_sum_reward,seed44_mean_max_coverage,seed45_noaug_successes,seed45_mean_sum_reward,seed45_mean_max_coverage\n')
    for row in rows:
        a=row['colorAugmentationSeed43']; b=row['colorAugmentationSeed44']
        f.write(f"{row['seed']},{a['successes']},{a['meanCumulativeReward']:.9f},{a['meanMaximumCoverageReward']:.9f},{b['successes']},{b['meanCumulativeReward']:.9f},{b['meanMaximumCoverageReward']:.9f},{row['successes']},{row['meanCumulativeReward']:.9f},{row['meanMaximumCoverageReward']:.9f}\n")
# Evaluation figure from saved result JSON only.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
fig,axs=plt.subplots(1,3,figsize=(18,6.4),constrained_layout=True)
colors={'43':'#3973C6','44':'#D9822B','45':'#16856B'}
for key in ('43','44','45'):
    obj=models[key]; rr=obj['perEvaluationSeed']; x=list(range(10))
    axs[0].plot(x,[r['successes'] for r in rr],'-o',color=colors[key],label=f"Seed {key} ({obj['augmentation']})")
    axs[1].plot(x,[r['meanCumulativeReward'] for r in rr],'-o',color=colors[key],label=f"Seed {key}")
    axs[2].plot(x,[r['meanMaximumCoverageReward'] for r in rr],'-o',color=colors[key],label=f"Seed {key}")
axs[0].set_title('Task successes per 8 episodes'); axs[0].set_ylabel('Successful episodes'); axs[0].set_ylim(-.15,3.3)
axs[1].set_title('Mean cumulative reward'); axs[1].set_ylabel('Reward per episode')
axs[2].set_title('Mean maximum coverage reward'); axs[2].set_ylabel('Normalized coverage reward')
for ax in axs:
    ax.set_xticks(range(10),[str(s) for s in seeds],rotation=45); ax.set_xlabel('Held-out simulator seed'); ax.grid(alpha=.25)
axs[0].legend(fontsize=8,loc='upper right'); axs[1].legend(fontsize=9); axs[2].legend(fontsize=9)
fig.suptitle('ACT PushT · 5k Fine-Tune: Color Augmentation vs No Augmentation',fontsize=17,weight='bold')
chart=ROOT/'media/charts/act-seed45-noaug-10seeds.png'; chart.parent.mkdir(parents=True,exist_ok=True); fig.savefig(chart,dpi=150,facecolor='white'); plt.close(fig)
# 1920x1080 summary card with embedded measured chart.
panel=ROOT/'media/screenshots/11-seed45-noaug-evaluation.png'; panel.parent.mkdir(parents=True,exist_ok=True)
canvas=Image.new('RGB',(1920,1080),'white'); draw=ImageDraw.Draw(canvas); fr=Path('/usr/share/fonts/truetype/dejavu')
fb=ImageFont.truetype(str(fr/'DejaVuSans-Bold.ttf'),30); fn=ImageFont.truetype(str(fr/'DejaVuSans.ttf'),19); fs=ImageFont.truetype(str(fr/'DejaVuSans.ttf'),16)
draw.text((960,38),'ACT PushT · No-Augmentation Training Evaluation',font=fb,fill='#111827',anchor='mt')
draw.text((960,90),'5,000 optimizer steps · RTX 4060 · 80 held-out episodes · seeds 1000–1009',font=fn,fill='#475569',anchor='mt')
im=Image.open(chart).convert('RGB'); im.thumbnail((1840,820),Image.Resampling.LANCZOS); canvas.paste(im,((1920-im.width)//2,145))
draw.text((960,1018),'3/80 successes (3.75%); all occurred on seeds 1000–1002. One training seed; reliability is not established.',font=fs,fill='#334155',anchor='mm')
canvas.save(panel,'PNG',optimize=True)
for png,webp,thumb in [(chart,ROOT/'media/charts/act-seed45-noaug-10seeds.webp',ROOT/'media/thumbnails/act-seed45-noaug-10seeds.webp'),(panel,ROOT/'media/screenshots/11-seed45-noaug-evaluation.webp',ROOT/'media/thumbnails/11-seed45-noaug-evaluation.webp')]:
    im=Image.open(png).convert('RGB'); im.save(webp,'WEBP',quality=90,method=6); im.thumbnail((480,270)); im.save(thumb,'WEBP',quality=85,method=6)
print(json.dumps({k:{x:v[x] for x in ['successes','successRatePercent','meanCumulativeReward','meanMaximumCoverageReward']} for k,v in models.items()},indent=2))
print('video verification',doc['videoVerification'])

#!/usr/bin/env python3
"""Validate and publish ACT seed51 held-out evaluation outputs additively."""
import csv,hashlib,json,shutil
from pathlib import Path
import cv2
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];PORT=ROOT.parents[1];RUNS=ROOT/'runs';RESULTS=ROOT/'results'
report=RESULTS/'act-seed51-unseen-horizon25-vs100-20261214'
summary=json.loads((report/'summary.json').read_text())
assert summary['results']['25']['episodes']==25 and summary['results']['100']['episodes']==25
all_videos=[];success_videos=[]
for h in (25,100):
 for seed in range(20261214,20261219):
  run=RUNS/f'eval-act-seed51-unseen-random-{seed}-5ep-h{h}-cpu-20261214'
  d=json.loads((run/'eval_info.json').read_text());m=d['per_task'][0]['metrics'];paths=m['video_paths']
  assert len(paths)==5,(run,len(paths))
  for i,p in enumerate(paths):
   p=Path(p);assert p.is_file(),p
   cap=cv2.VideoCapture(str(p));n=0
   while True:
    ok,_=cap.read()
    if not ok:break
    n+=1
   cap.release();assert n>0,(p,n)
   all_videos.append({'path':str(p.relative_to(ROOT)),'action_horizon':h,'environment_seed':seed,'episode_index':i,'decoded_frames':n,'success':bool(m['successes'][i]),'bytes':p.stat().st_size})
   if h==25 and m['successes'][i]:success_videos.append((p,seed,i,n))
assert len(all_videos)==50 and len(success_videos)==4
(report/'video-validation.json').write_text(json.dumps({'validatedVideos':len(all_videos),'decodedVideos':len(all_videos),'totalDecodedFrames':sum(x['decoded_frames'] for x in all_videos),'videos':all_videos},indent=2)+'\n')
(RESULTS/'act-seed49-51-unseen-random5seeds-20261214'/'video-validation.json').write_text(json.dumps({'validatedVideos':len(all_videos),'decodedVideos':len(all_videos),'totalDecodedFrames':sum(x['decoded_frames'] for x in all_videos),'videos':[x for x in all_videos if x['action_horizon']==25]},indent=2)+'\n')
# Copy the analysis charts to normal media and create 16:9 web and thumbnail variants.
charts=[(report/'act-seed51-unseen-horizon25-vs100.png','act-seed51-unseen-horizon25-vs100-20261214'),(RESULTS/'pusht-dataset-quality-audit-20261214'/'pusht-demo-reward-distribution.png','pusht-demo-reward-distribution-20261214'),(RESULTS/'act-seed49-51-unseen-random5seeds-20261214'/'act-seed49-vs51-unseen-random.png','act-seed49-vs51-unseen-random-20261214')]
for src,name in charts:
 dst=ROOT/'media/charts'/f'{name}.png';dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():shutil.copy2(src,dst)
# Preserve each actual successful rollout clip separately, with the environment seed in its name.
video_media=[]
for src,seed,ep,n in success_videos:
 dst=ROOT/'media/videos'/f'act-seed51-h25-success-seed{seed}-episode{ep}-20261214.mp4';dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():shutil.copy2(src,dst)
 video_media.append({'path':str(dst.relative_to(ROOT)),'seed':seed,'episode':ep,'decodedFrames':n})

# Documents: append only when this dated heading is absent.
marker='### Independent seed51 unseen-random action-horizon evaluation (2026-12-14)'
readme=f'''\n\n{marker}\n\nThe seed51 checkpoint was evaluated on the same five previously unused randomized simulator seeds at both action horizons, with five episodes per seed and CPU inference. At 25 action steps it succeeded in 4/25 episodes (16%), mean cumulative reward 99.418, and mean peak normalized coverage reward 0.8320. At 100 action steps it succeeded in 0/25, mean reward 65.777, and mean peak coverage reward 0.5931. The paired mean differences (25 minus 100) were +33.641 reward and +0.2390 normalized coverage. This is one checkpoint and one small test block; it does not establish reliable completion or universal superiority of the shorter horizon. All 50 MP4s were decoded; four actual successful 25-step rollouts are preserved under `media/videos/`. Raw JSON, episode CSV, paired deltas, validation, and chart are in `results/act-seed51-unseen-horizon25-vs100-20261214/`.\n\n### PushT demonstration data-quality audit (2026-12-14)\n\nThe pinned `lerobot/pusht` v3.0 episode metadata contains 206 demonstrations and 25,650 frames. In `gym-pusht==0.1.8`, success requires coverage greater than 0.95 and the normalized reward is `clip(coverage/0.95, 0, 1)`. The episode table reports no success flag and no episode with maximum normalized reward reaching 1.0; its maximum is 0.94888 (about 0.9014 raw coverage). These are near-target demonstrations, not success-labeled expert episodes. The audit and per-episode values are in `results/pusht-dataset-quality-audit-20261214/`; the original pinned cache was not changed.\n'''
for f,content in [(ROOT/'README.md',readme),(ROOT/'technical-notes.md',f'''\n\n{marker}\n\n同一个 seed51 checkpoint 在全新随机环境 seed 20261214–20261218 上做配对测试，每组 5 局。CPU 推理下，25 步动作块成功 4/25（16%），平均累计奖励 99.418、平均最高归一化覆盖奖励 0.8320；100 步动作块成功 0/25，奖励 65.777、覆盖 0.5931。配对均值差（25−100）为奖励 +33.641、覆盖 +0.2390。这说明本 checkpoint 在此测试集上短动作块较好，但单 checkpoint、小样本不能证明可靠泛化。50 段视频全部解码，4 段真实成功回放保存在 `media/videos/`。\n\nPushT 数据审计：gym-pusht 0.1.8 的 success 条件为覆盖率 >0.95，奖励为 `clip(coverage/0.95, 0, 1)`。固定版本的 206 段示范、25,650 帧中，存储的 success flag 全为 false，episode 最大归一化奖励均小于 1；最高值 0.94888，对应原始覆盖率约 0.9014。该数据集包含较接近目标的演示，但没有 success 标注的示范，不能把它称作成功专家轨迹。原缓存保持不变，审计逐局数据见 `results/pusht-dataset-quality-audit-20261214/`。\n'''),(ROOT/'reproduction.md',f'''\n\n{marker}\n\nRun `src/eval_act_seed49_seed51_unseen_random5seeds_cpu_20261214.sh` to reproduce the 25-step comparison, then `src/eval_act_seed51_unseen_random_h100_cpu_20261214.sh` for the matched 100-step condition. Both scripts use CPU inference, five new environment seed arguments (20261214–20261218), five episodes per seed and unique output directories. Run `src/build_seed51_unseen_horizon_report.py` to aggregate episode and paired-delta CSV/JSON and the chart; run `src/aggregate_act_unseen_cpu_and_audit_pusht.py` to regenerate the dataset-quality audit. The pinned source dataset is not modified.\n''')]:
 s=f.read_text(errors='ignore');
 if marker not in s:f.write_text(s+content)

sources=ROOT/'sources.md';s=sources.read_text(errors='ignore');src_note='gym-pusht 0.1.8 installed source `gym_pusht/envs/pusht.py` (success threshold and normalized coverage reward); package version and source behavior recorded in `results/pusht-dataset-quality-audit-20261214/summary.json`.\n'
if src_note.strip() not in s:sources.write_text(s+'\n\n## Local implementation source\n\n'+src_note)

# Project and metrics metadata.
proj_path=ROOT/'project.json';proj=json.loads(proj_path.read_text());proj['results']+=' On a new 25-episode randomized seed block, seed51 at action horizon 25 scored 4/25 successes vs 0/25 at horizon 100; mean max normalized coverage was 0.8320 vs 0.5931. All 50 paired-condition videos decoded. This is one checkpoint and small test block, so the project remains In Progress.'
proj.setdefault('metrics',{})['seed51UnseenRandomHorizon25Vs10020261214']=summary
proj.setdefault('metrics',{})['pushtDemoDataQualityAudit20261214']=json.loads((RESULTS/'pusht-dataset-quality-audit-20261214/summary.json').read_text())
proj.setdefault('charts',[])
for p,_ in charts:
 rel=str((ROOT/'media/charts'/p.name).relative_to(ROOT))
 if rel not in proj['charts']:proj['charts'].append(rel)
proj.setdefault('additionalVideos',[])
for item in video_media:
 if item['path'] not in [x.get('path') if isinstance(x,dict) else x for x in proj['additionalVideos']]:proj['additionalVideos'].append({'path':item['path'],'caption':f"Actual successful Gymnasium PushT rollout from seed51 checkpoint, horizon 25; environment seed {item['seed']}, episode {item['episode']}.",'source':'LeRobot evaluation video','executionLocation':'Local computer, CPU inference'})
proj.setdefault('limitations',[])
for item in ['ACT success remains limited: the seed51 checkpoint succeeded in 4/25 unseen randomized episodes at horizon 25 and 0/25 at horizon 100.','The pinned PushT demonstration metadata has no success-labeled episodes; all 206 stored episodes have false next.success and peak normalized reward below 1.0.']:
 if item not in proj['limitations']:proj['limitations'].append(item)
proj['executionMode']=list(dict.fromkeys(proj.get('executionMode',[])+['Fine-tuning','Simulation']))
proj_path.write_text(json.dumps(proj,indent=2,ensure_ascii=False)+'\n')
metrics_path=ROOT/'metrics.json';metrics=json.loads(metrics_path.read_text());metrics['seed51UnseenRandomHorizon25Vs10020261214']=summary;metrics['pushtDemoDataQualityAudit20261214']=json.loads((RESULTS/'pusht-dataset-quality-audit-20261214/summary.json').read_text());metrics_path.write_text(json.dumps(metrics,indent=2)+'\n')
# Keep website-facing metadata synchronized.
for filename in ['README.md','technical-notes.md','reproduction.md','project.json']:
 src=ROOT/filename; dst=ROOT/'web-assets/metadata'/filename;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)

# Copy web assets and create compressed/thumbnail variants.
wa=ROOT/'web-assets';(wa/'charts').mkdir(exist_ok=True);(wa/'metrics').mkdir(exist_ok=True);(wa/'thumbnails').mkdir(exist_ok=True);(wa/'videos').mkdir(exist_ok=True)
web_files=[]
for src,name in charts:
 png=wa/'charts'/f'{name}.png';webp=wa/'charts'/f'{name}.webp';thumb=wa/'thumbnails'/f'{name}-thumb.webp'
 shutil.copy2(src,png)
 im=Image.open(src).convert('RGB');im.save(webp,'WEBP',quality=88,method=6);im.thumbnail((480,270));im.save(thumb,'WEBP',quality=82,method=6)
 web_files.extend([png,webp,thumb])
for src,name in [(RESULTS/'act-seed51-unseen-horizon25-vs100-20261214'/'summary.json','act-seed51-unseen-horizon25-vs100-20261214-summary.json'),(RESULTS/'act-seed51-unseen-horizon25-vs100-20261214'/'per-episode.csv','act-seed51-unseen-horizon25-vs100-20261214-per-episode.csv'),(RESULTS/'act-seed51-unseen-horizon25-vs100-20261214'/'paired-deltas.csv','act-seed51-unseen-horizon25-vs100-20261214-paired-deltas.csv'),(RESULTS/'act-seed51-unseen-horizon25-vs100-20261214'/'video-validation.json','act-seed51-unseen-horizon25-vs100-20261214-video-validation.json'),(RESULTS/'pusht-dataset-quality-audit-20261214'/'summary.json','pusht-dataset-quality-audit-20261214-summary.json'),(RESULTS/'pusht-dataset-quality-audit-20261214'/'per-episode.csv','pusht-dataset-quality-audit-20261214-per-episode.csv'),(ROOT/'../act-imitation/configs/pusht-top-half-near-success-episode-selection-seed55-20261214.json','pusht-top-half-near-success-episode-selection-seed55-20261214.json')]:
 if src.exists():dst=wa/'metrics'/name;shutil.copy2(src,dst);web_files.append(dst)
for src,seed,ep,n in success_videos:
 dst=wa/'videos'/f'act-seed51-h25-success-seed{seed}-episode{ep}-20261214.mp4';shutil.copy2(src,dst);web_files.append(dst)

# Add unique files to the project web asset manifest, refresh all tracked sizes and hashes.
manifest_path=wa/'asset-manifest.json';manifest=json.loads(manifest_path.read_text());existing={x.get('path') for x in manifest.get('files',[])}
for f in web_files:
 rel=str(f.relative_to(wa))
 if rel in existing:continue
 typ=f.suffix.lstrip('.').lower();purpose='Paired ACT seed51 horizon evaluation or PushT source data-quality audit'
 item={'path':rel,'type':typ,'purpose':purpose,'size_bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'coordinate_frame':None,'units':'Normalized PushT reward/coverage for metrics' if typ in ('csv','json') else None,'sampling_rate_hz':None,'joint_names':None,'joint_order':None,'rotation_representation':None,'source':'Local LeRobot ACT evaluation JSON, pinned lerobot/pusht v3.0 episode metadata, and actual Gymnasium PushT rollouts; see sources.md','license':'Project-generated output; upstream licenses listed in sources.md','execution_mode':'Fine-tuning; Simulation; Open-source Reproduction','verified':True,'known_limitations':['Small held-out episode block; policy remains In Progress.']}
 manifest.setdefault('files',[]).append(item);existing.add(rel)
# Recompute hashes and sizes for all tracked local assets without changing paths.
for x in manifest.get('files',[]):
 f=wa/x['path']
 if f.is_file():x['size_bytes']=f.stat().st_size;x['sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
manifest_path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')

# Add a small, standalone handoff package for the website agent.
export=PORT/'Robotics-AI-Web-Export/10-robot-learning-vla/act-imitation/seed51-horizon25-vs100-20261214'
if export.exists():raise FileExistsError(f'Export package exists; refusing overwrite: {export}')
(export/'metrics').mkdir(parents=True);(export/'charts').mkdir();(export/'videos').mkdir();(export/'metadata').mkdir()
for src in [report/'summary.json',report/'per-episode.csv',report/'paired-deltas.csv',report/'video-validation.json',RESULTS/'pusht-dataset-quality-audit-20261214'/'summary.json',RESULTS/'pusht-dataset-quality-audit-20261214'/'per-episode.csv']:
 shutil.copy2(src,export/'metrics'/src.name)
for src,name in charts:shutil.copy2(src,export/'charts'/f'{name}.png')
for src,seed,ep,n in success_videos:shutil.copy2(src,export/'videos'/f'act-seed51-h25-success-seed{seed}-episode{ep}-20261214.mp4')
for f in [ROOT/'project.json',ROOT/'README.md',ROOT/'technical-notes.md',ROOT/'reproduction.md',ROOT/'sources.md',ROOT/'src/eval_act_seed49_seed51_unseen_random5seeds_cpu_20261214.sh',ROOT/'src/eval_act_seed51_unseen_random_h100_cpu_20261214.sh',ROOT/'src/build_seed51_unseen_horizon_report.py',ROOT/'src/aggregate_act_unseen_cpu_and_audit_pusht.py']:
 shutil.copy2(f,export/'metadata'/f.name)
(export/'README.md').write_text('# ACT seed51 held-out evaluation handoff\n\nSame checkpoint; five previously unused randomized PushT environment seeds; five episodes per seed at horizons 25 and 100; CPU inference. Four successful h25 rollouts are included as raw Gymnasium videos. All 50 clips were decoded. Metrics and dataset-quality audit are directly derived from saved LeRobot `eval_info.json` and the pinned episode parquet. This remains an In Progress experiment. See `metadata/README.md`, `metadata/reproduction.md`, `metrics/summary.json`, and `metrics/video-validation.json`.\n')
files=[]
for f in sorted(x for x in export.rglob('*') if x.is_file() and x.name!='asset-manifest.json'):
 rel=str(f.relative_to(export));files.append({'path':rel,'type':f.suffix.lstrip('.'),'purpose':'ACT evaluation or PushT dataset audit handoff','size_bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'verified':True})
(export/'asset-manifest.json').write_text(json.dumps({'projectId':'act-imitation','category':'10-robot-learning-vla','status':'In Progress','experiment':'seed51 action-horizon comparison and pinned PushT data audit','files':files},indent=2)+'\n')
# Update web export global catalog additively.
ix=PORT/'Robotics-AI-Web-Export/index.json';idx=json.loads(ix.read_text());idx['generatedOn']='2026-12-14'
record={'id':'act-imitation-seed51-horizon25-vs100-20261214','category':'10-robot-learning-vla','title':'ACT seed51 unseen-seed action-horizon comparison','status':'In Progress','projectRoot':'10-robot-learning-vla/act-imitation','assetManifest':str(export.relative_to(PORT)/'asset-manifest.json'),'experimentPackage':str(export.relative_to(PORT))}
if not any(x.get('id')==record['id'] for x in idx.get('projects',[])):idx.setdefault('projects',[]).append(record)
existing_paths={a.get('path') for a in idx.get('assets',[])}
for f in sorted(x for x in export.rglob('*') if x.is_file() and x.name!='asset-manifest.json'):
 rel=str(f.relative_to(PORT))
 if rel in existing_paths:continue
 idx.setdefault('assets',[]).append({'projectId':'act-imitation','category':'10-robot-learning-vla','projectRoot':'10-robot-learning-vla/act-imitation','path':rel,'fileType':'video' if f.suffix=='.mp4' else ('image' if f.suffix=='.png' else 'data/documentation'),'purpose':'ACT seed51 matched horizon comparison and PushT demonstration audit','sizeBytes':f.stat().st_size,'format':f.suffix.lstrip('.'),'source':'Local held-out Gymnasium evaluation and pinned LeRobot PushT episode metadata','license':'Project-generated experiment outputs; upstream sources referenced in packaged metadata','executionMode':'Fine-tuning + Simulation + Open-source Reproduction','verified':True,'knownLimitations':['Small held-out episode set; project remains In Progress.']});existing_paths.add(rel)
ix.write_text(json.dumps(idx,indent=2)+'\n')
print(json.dumps({'validatedVideos':len(all_videos),'successClips':len(success_videos),'exportFiles':len(files),'manifestFiles':len(manifest['files']),'package':str(export.relative_to(PORT))},indent=2))

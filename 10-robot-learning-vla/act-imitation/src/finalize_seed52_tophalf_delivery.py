#!/usr/bin/env python3
"""Create web handoff and synchronize ACT seed52 subset evidence."""
import hashlib,json,shutil
from pathlib import Path
import cv2
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];PORT=ROOT.parents[1];RES=ROOT/'results/act-seed52-top-half-fixed20-20261214';summary=json.loads((RES/'summary.json').read_text())
items=json.loads((RES/'video-validation.json').read_text())['videos'];assert len(items)==10
for v in items:
 p=ROOT/v['path'];assert p.is_file();cap=cv2.VideoCapture(str(p));n=0
 while True:
  ok,_=cap.read()
  if not ok:break
  n+=1
 cap.release();assert n==v['framesDecoded']
chart=RES/'act-seed52-tophalf-fixed20-comparison.png';media_chart=ROOT/'media/charts/act-seed52-tophalf-fixed20-comparison-20261214.png';media_chart.parent.mkdir(parents=True,exist_ok=True)
if not media_chart.exists():shutil.copy2(chart,media_chart)
vids=[]
for i,v in enumerate(items):
 src=ROOT/v['path'];dst=ROOT/'media/videos'/f'act-seed52-tophalf-fixed20-episode{i}-20261214.mp4';dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():shutil.copy2(src,dst)
 vids.append(str(dst.relative_to(ROOT)))
marker='### ACT high-return demonstration subset follow-up (seed52, 2026-12-14)'
readme=f'''\n\n{marker}\n\nA fresh 5,000-step ACT fine-tune (seed52, batch2, AdamW 5e-6, ColorJitter) started from the unchanged 100k checkpoint and trained only on 103/206 demonstrations whose per-episode maximum normalized reward was at least the pinned dataset median (0.89673). Final logged loss was 0.066; training took 195 seconds on the local RTX 4060. None of these selected episodes carries a stored success flag.\n\nOn the same 20 runtime-asserted fixed simulator states used by seed49 and seed51, horizon 25 scored 2/20 terminal successes, mean cumulative reward 101.901 and mean maximum normalized coverage 0.8092. The unchanged 100k base scored 5/20 (113.836, 0.8469); full-data seed49 scored 7/20 (78.192, 0.8036); full-data seed51 scored 6/20 (93.820, 0.8092). The top-half data filter did not improve task success over full-data fine-tuning. Ten emitted rollout videos decoded; all 20 episode metrics and 40 reset assertions are retained. The result remains In Progress. See `results/act-seed52-top-half-fixed20-20261214/` and the 21-file web package.\n'''
tech=f'''\n\n{marker}\n\nseed52 从原始 100k ACT checkpoint 开始，重新初始化 AdamW，在 206 条演示中只训练最大归一化奖励不低于中位数 0.89673 的 103 条。训练 5,000 步，batch2、5e-6、ColorJitter，本机 RTX 4060 用时 195 秒，最终日志 loss=0.066。筛选出的演示没有任何 success 标记。\n\n在 seed49 和 seed51 使用的同一组 20 个运行时断言固定状态、25 步 action horizon 上，seed52 成功 2/20，均值回报 101.901、最大覆盖奖励 0.8092。100k base 为 5/20、113.836、0.8469；全量数据 seed49 为 7/20、78.192、0.8036；全量 seed51 为 6/20、93.820、0.8092。因此高回报子集没有提升 terminal success，平均覆盖仅与 seed51 接近。十段生成视频全部解码，20 局指标及 40 次 reset 断言均保留。不能标记 Completed。\n'''
repro=f'''\n\n{marker}\n\nThe exact selected episode indices and threshold are in `configs/pusht-top-half-near-success-episode-selection-seed55-20261214.json`. `src/train_act_tophalf_seed52_4060_guarded.sh` creates a unique 5,000-step run with a 7,500 MiB GPU limit and 10-minute log-stall guard. After training, `src/eval_act_tophalf_seed52_fixed20_cuda4060.sh` evaluates the checkpoint at horizon25 on the same 20 asserted reset states as seeds49/51. `src/build_seed52_tophalf_report.py` regenerates the episode summary/chart and decodes available clips; `src/finalize_seed52_tophalf_delivery.py` makes the web package and synchronizes metadata.\n'''
for f,c in [(ROOT/'README.md',readme),(ROOT/'technical-notes.md',tech),(ROOT/'reproduction.md',repro)]:
 s=f.read_text(errors='ignore')
 if marker not in s:f.write_text(s+c)
projpath=ROOT/'project.json';proj=json.loads(projpath.read_text());proj['results']+=' The seed52 5k fine-tune on 103/206 above-median-return episodes scored 2/20 on the same asserted states at horizon25 (mean reward 101.901; max coverage 0.8092), versus full-data seed49 7/20 and seed51 6/20. The high-return subset did not improve terminal success; retain In Progress.'
proj.setdefault('metrics',{})['seed52TopHalfFixed20_20261214']=summary;proj.setdefault('charts',[]);ch=str(media_chart.relative_to(ROOT))
if ch not in proj['charts']:proj['charts'].append(ch)
proj.setdefault('additionalVideos',[])
for i,p in enumerate(vids):
 item={'path':p,'caption':f'Actual ACT seed52 PushT rollout on runtime-asserted fixed initial state {i}; episode metrics are retained in the evaluation JSON.','executionLocation':'Local computer, RTX 4060'}
 if not any(isinstance(a,dict) and a.get('path')==p for a in proj['additionalVideos']):proj['additionalVideos'].append(item)
proj.setdefault('limitations',[])
for l in summary['limitations']:
 if l not in proj['limitations']:proj['limitations'].append(l)
projpath.write_text(json.dumps(proj,indent=2,ensure_ascii=False)+'\n');mp=ROOT/'metrics.json';md=json.loads(mp.read_text());md['seed52TopHalfFixed20_20261214']=summary;mp.write_text(json.dumps(md,indent=2)+'\n')
for filename in ['README.md','technical-notes.md','reproduction.md','project.json']:shutil.copy2(ROOT/filename,ROOT/'web-assets/metadata'/filename)
wa=ROOT/'web-assets';(wa/'charts').mkdir(exist_ok=True);(wa/'metrics').mkdir(exist_ok=True);(wa/'thumbnails').mkdir(exist_ok=True);(wa/'videos').mkdir(exist_ok=True)
png=wa/'charts/act-seed52-tophalf-fixed20-comparison-20261214.png';webp=wa/'charts/act-seed52-tophalf-fixed20-comparison-20261214.webp';thumb=wa/'thumbnails/act-seed52-tophalf-fixed20-comparison-20261214-thumb.webp';shutil.copy2(chart,png);im=Image.open(chart).convert('RGB');im.save(webp,'WEBP',quality=88,method=6);im.thumbnail((480,270));im.save(thumb,'WEBP',quality=82,method=6)
webfiles=[png,webp,thumb]
for src,name in [(RES/'summary.json','act-seed52-top-half-fixed20-20261214-summary.json'),(RES/'per-episode.csv','act-seed52-top-half-fixed20-20261214-per-episode.csv'),(RES/'video-validation.json','act-seed52-top-half-fixed20-20261214-video-validation.json'),(ROOT/'configs/pusht-top-half-near-success-episode-selection-seed55-20261214.json','pusht-top-half-near-success-episode-selection-seed55-20261214.json')]:
 dst=wa/'metrics'/name;shutil.copy2(src,dst);webfiles.append(dst)
for p in vids:
 dst=wa/'videos'/Path(p).name;shutil.copy2(ROOT/p,dst);webfiles.append(dst)
manp=wa/'asset-manifest.json';man=json.loads(manp.read_text());present={x.get('path') for x in man['files']}
for f in webfiles:
 rel=str(f.relative_to(wa))
 if rel not in present:man['files'].append({'path':rel,'type':f.suffix.lstrip('.'),'purpose':'ACT seed52 high-return-subset versus full-data policy comparison','size_bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'coordinate_frame':'PushT simulator coordinates for chart/video only','units':'Normalized reward/coverage','sampling_rate_hz':10 if f.suffix=='.mp4' else None,'joint_names':None,'joint_order':None,'rotation_representation':None,'source':'Local RTX 4060 LeRobot training and Gymnasium PushT evaluations on pinned public dataset','license':'Generated experiment outputs; upstream license in sources.md','execution_mode':'Fine-tuning; Simulation; Public Dataset Replay','verified':True,'known_limitations':['2/20 success; one training seed and fixed-state test block.']});present.add(rel)
for x in man['files']:
 f=wa/x['path']
 if f.is_file():x['size_bytes']=f.stat().st_size;x['sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
manp.write_text(json.dumps(man,indent=2,ensure_ascii=False)+'\n')
export=PORT/'Robotics-AI-Web-Export/10-robot-learning-vla/act-imitation/seed52-top-half-20261214'
if export.exists():raise FileExistsError(export)
for d in ['metrics','charts','videos','metadata']:(export/d).mkdir(parents=True)
for src in [RES/'summary.json',RES/'per-episode.csv',RES/'video-validation.json',ROOT/'configs/pusht-top-half-near-success-episode-selection-seed55-20261214.json']:shutil.copy2(src,export/'metrics'/src.name)
shutil.copy2(chart,export/'charts'/chart.name)
for p in vids:shutil.copy2(ROOT/p,export/'videos'/Path(p).name)
for f in [ROOT/'project.json',ROOT/'README.md',ROOT/'technical-notes.md',ROOT/'reproduction.md',ROOT/'sources.md',ROOT/'src/train_act_tophalf_seed52_4060_guarded.sh',ROOT/'src/eval_act_tophalf_seed52_fixed20_cuda4060.sh',ROOT/'src/build_seed52_tophalf_report.py']:
 shutil.copy2(f,export/'metadata'/f.name)
(export/'README.md').write_text('ACT seed52 was fine-tuned on the 103 above-median-reward episodes of pinned PushT v3.0. On the same 20 runtime-asserted states used for full-data seed49/51, it scored 2/20 at horizon25; all 10 emitted H.264 videos decoded. The subset contains no stored success labels. Project remains In Progress.\n')
files=[]
for f in sorted(x for x in export.rglob('*') if x.is_file() and x.name!='asset-manifest.json'):files.append({'path':str(f.relative_to(export)),'type':f.suffix.lstrip('.'),'size_bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'verified':True})
(export/'asset-manifest.json').write_text(json.dumps({'projectId':'act-imitation','category':'10-robot-learning-vla','status':'In Progress','files':files},indent=2)+'\n')
ix=PORT/'Robotics-AI-Web-Export/index.json';index=json.loads(ix.read_text());index['generatedOn']='2026-12-14';rec={'id':'act-imitation-seed52-top-half-20261214','category':'10-robot-learning-vla','title':'ACT seed52 high-return PushT subset comparison','status':'In Progress','projectRoot':'10-robot-learning-vla/act-imitation','assetManifest':str(export.relative_to(PORT)/'asset-manifest.json'),'experimentPackage':str(export.relative_to(PORT))}
if not any(x.get('id')==rec['id'] for x in index['projects']):index['projects'].append(rec)
existing={a.get('path') for a in index['assets']}
for f in sorted(x for x in export.rglob('*') if x.is_file() and x.name!='asset-manifest.json'):
 rel=str(f.relative_to(PORT))
 if rel not in existing:index['assets'].append({'projectId':'act-imitation','category':'10-robot-learning-vla','projectRoot':'10-robot-learning-vla/act-imitation','path':rel,'fileType':'video' if f.suffix=='.mp4' else ('image' if f.suffix=='.png' else 'data/documentation'),'purpose':'ACT seed52 high-return-subset training, evaluation and rollout evidence','sizeBytes':f.stat().st_size,'format':f.suffix.lstrip('.'),'source':'Local LeRobot ACT fine-tuning and held-out Gymnasium PushT evaluation','license':'Generated outputs; upstream sources in package metadata/sources.md','executionMode':'Fine-tuning + Simulation + Public Dataset Replay','verified':True,'knownLimitations':['2/20 success; exploratory fixed-state set.']});existing.add(rel)
ix.write_text(json.dumps(index,indent=2)+'\n')
print(json.dumps({'successes':summary['evaluation']['successes'],'episodes':20,'videosDecoded':len(items),'packageFiles':len(files)},indent=2))

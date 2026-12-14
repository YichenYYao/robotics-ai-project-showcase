#!/usr/bin/env python3
"""Build relative-path project metadata and a checksummed web asset manifest."""
from __future__ import annotations
import argparse, hashlib, json, shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
WEB=ROOT/'web-assets'
MET=json.loads((ROOT/'metrics.json').read_text())
screens=[
 ('01-observation-sequence','Three source observations from public PushT expert episode 0.'),
 ('02-state-action-trajectory','Observed agent point and demonstrated control-point path in native PushT units.'),
 ('03-state-action-timeseries','State and action x/y signals over the recorded 10 Hz episode.'),
 ('04-reward-and-outcome','Per-frame dataset reward and the actual unsuccessful terminal flag.'),
 ('05-schema-and-provenance','Dataset revision, field meanings, units, license and data limitations.'),
]
captions=[{'png':f'media/screenshots/{n}.png','webp':f'media/screenshots/{n}.webp','thumbnail':f'media/thumbnails/{n}.webp','caption':caption} for n,caption in screens]
project={
 'id':'lerobot-dataset','category':'10-robot-learning-vla','title':'LeRobot PushT Dataset Replay and Analysis',
 'subtitle':'Version-pinned public simulation demonstration inspection',
 'shortDescription':f"Analyzed one public PushT expert episode: {MET['frameCount']} frames at {MET['samplingRateHz']} Hz; the recorded terminal success flag is false.",
 'description':'This project exports and inspects one expert demonstration from the public LeRobot PushT dataset. It visualizes source observation frames, state and action paths, time series and per-frame rewards. The sample is planar simulator data, not physical robot teleoperation.',
 'technicalObjectives':['Preserve source observations and state/action samples with versioned provenance.','Visualize actual dataset values without converting native units.','Expose episode outcome and missing hardware/joint fields honestly.'],
 'techStack':['LeRobot 0.4.4 dataset API','Python 3.12','NumPy','Matplotlib','Pillow'],
 'implementation':'Public episode 0 is exported through LeRobotDataset; a CPU analysis script parses the included CSV and creates plots and image cards. No model inference or training is performed.',
 'experimentalSetup':MET['execution'],
 'results':f"One public episode contains {MET['frameCount']} frames across {MET['durationSeconds']:.1f} seconds at {MET['samplingRateHz']} Hz. Mean next.reward is {MET['meanReward']:.6f}; terminal success is {str(MET['terminalSuccess']).lower()}.",
 'metrics':{'episodeCount':MET['episodeCount'],'frameCount':MET['frameCount'],'samplingRateHz':MET['samplingRateHz'],'durationSeconds':MET['durationSeconds'],'terminalSuccess':MET['terminalSuccess'],'meanReward':MET['meanReward'],'agentPathLengthNativeUnits':MET['agentPathLengthNativeUnits']},
 'coverImage':'media/cover.webp','demoVideo':'media/demo.mp4','screenshots':captions,
 'screenshotCaptions':[x['caption'] for x in captions],
 'charts':['media/charts/state-action-trajectory.png','media/charts/state-action-timeseries.png'],
 'sourceCodePath':'src/','documentationPath':'README.md','status':'Completed',
 'executionMode':['Public Dataset Replay','Custom Implementation'],
 'attribution':'Public LeRobot PushT episode; not collected by this project.',
 'originalRepository':'https://github.com/huggingface/lerobot',
 'license':'Project analysis code: MIT; source dataset: MIT per dataset card; LeRobot: Apache-2.0.',
 'environment':MET['execution'],
 'limitations':MET['limitations']+['Video is a 15-second H.264 montage of evidence cards, not a continuous simulation recording.']
}
(ROOT/'project.json').write_text(json.dumps(project,indent=2,ensure_ascii=False)+'\n')
if WEB.exists():
    # This is a new project folder; refuse stale generated site copies to avoid accidental replacement.
    parser=argparse.ArgumentParser(); parser.add_argument('--refresh',action='store_true'); args=parser.parse_args()
    if any(WEB.iterdir()) and not args.refresh: raise SystemExit(f'Refusing to overwrite non-empty generated directory without --refresh: {WEB}')
else: WEB.mkdir(parents=True)
for f in sorted(ROOT.rglob('*')):
    if not f.is_file() or WEB in f.parents or f.name=='asset-manifest.json': continue
    if any(part in {'.cache','.venv','.local-only'} for part in f.relative_to(ROOT).parts): continue
    rel=f.relative_to(ROOT)
    dst=WEB/rel
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(f,dst)
for name in ('project.json','README.md','technical-notes.md','reproduction.md','sources.md','requirements.txt'):
    src=ROOT/name
    if src.is_file():
        dst=WEB/'metadata'/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dst)
files=[]
for f in sorted(x for x in WEB.rglob('*') if x.is_file() and x.name!='asset-manifest.json'):
    rel=f.relative_to(WEB).as_posix(); ext=f.suffix.lower().lstrip('.') or 'file'
    if rel.startswith('media/screenshots/'): purpose='Actual source observations or data-derived evaluation visualization'
    elif rel.startswith('media/charts/'): purpose='Chart computed from the included public episode CSV'
    elif rel=='media/demo.mp4': purpose='15-second H.264 montage of evidence cards; not a simulation recording'
    elif rel.startswith('results/'): purpose='Version-pinned public dataset episode export'
    else: purpose='Source code, configuration, metrics or documentation'
    files.append({'path':rel,'type':ext,'purpose':purpose,'size_bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'coordinate_frame':MET['coordinateFrame'],'units':MET['units'],'sampling_rate_hz':MET['samplingRateHz'] if rel.startswith('results/') else None,'joint_names':[],'joint_order':[],'rotation_representation':None,'source':'lerobot/pusht v3.0 episode 0; see sources.md','license':'MIT per dataset card; see sources.md','execution_mode':'Public Dataset Replay; CPU analysis','verified':True})
manifest={'projectName':project['title'],'projectId':project['id'],'category':project['category'],'status':project['status'],'executionMode':project['executionMode'],'source':'See sources.md','license':project['license'],'verified':True,'coordinateFrame':MET['coordinateFrame'],'units':MET['units'],'samplingRateHz':MET['samplingRateHz'],'jointNames':[],'jointOrder':[],'rotationRepresentation':None,'knownLimitations':project['limitations'],'files':files}
(WEB/'asset-manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'project':str(ROOT/'project.json'),'assets':len(files),'manifest':str(WEB/'asset-manifest.json')},indent=2))

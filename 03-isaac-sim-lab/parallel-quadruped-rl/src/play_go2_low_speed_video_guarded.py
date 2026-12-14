#!/usr/bin/env python3
"""Wait for an idle RTX 5090, then record a held-out low-speed Go2 policy rollout."""
import argparse, csv, json, os, signal, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

def now(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
def gpu(index):
    rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines(),skipinitialspace=True))
    row=next(r for r in rows if int(r[0])==index)
    return {'index':index,'name':row[1],'used_mib':int(row[2]),'total_mib':int(row[3]),'utilization_percent':int(row[4])}
def main():
    p=argparse.ArgumentParser();p.add_argument('--project-dir',type=Path,required=True);p.add_argument('--isaaclab-dir',type=Path,required=True);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--gpu-index',type=int,default=0);p.add_argument('--memory-cap',type=int,default=30000);p.add_argument('--idle-memory',type=int,default=8000);p.add_argument('--idle-util',type=int,default=15);p.add_argument('--stall',type=int,default=900);a=p.parse_args()
    proj=a.project_dir.resolve();lab=a.isaaclab_dir.resolve();run=a.run_dir.resolve()
    if run.exists(): raise SystemExit(f'Refusing existing output directory: {run}')
    run.mkdir(parents=True);(run/'logs').mkdir();(run/'checkpoint').mkdir()
    source=proj/'runs/guarded-go2-low-speed-20261214-seed44-2000it/output/model_final.pt';target=run/'checkpoint/model_final.pt'
    if not source.is_file(): raise SystemExit(f'Missing checkpoint: {source}')
    subprocess.run(['cp','--reflink=auto','--',str(source),str(target)],check=True)
    state={'status':'waiting_for_gpu','created_utc':now(),'gpu_index':a.gpu_index,'guard':{'max_total_mib':a.memory_cap,'idle_memory_mib':a.idle_memory,'idle_utilization_percent':a.idle_util,'stall_seconds':a.stall},'source_checkpoint':str(source),'playback_steps':500,'evaluation_seed':507}
    status=run/'status.json'
    def save(): status.write_text(json.dumps(state,indent=2)+'\n')
    stable=0;start=time.monotonic()
    while time.monotonic()-start < 24*3600:
        snapshot=gpu(a.gpu_index);state['last_gpu_snapshot']=snapshot;state['last_check_utc']=now();stable=stable+1 if snapshot['used_mib']<=a.idle_memory and snapshot['utilization_percent']<=a.idle_util else 0;state['stable_samples']=stable;save()
        if stable>=3: break
        time.sleep(30)
    else:
        state['status']='timed_out_waiting_for_gpu';save();return 2
    script=proj/'src/play_go2_low_speed_record_video.py'
    out=run/'output'
    cmd=[str(lab/'isaaclab.sh'),'-p',str(script),'--checkpoint',str(target),'--output_dir',str(out),'--num_envs','1','--seed','507','--device','cuda:0','--video','--video_length','500','--video_interval','0','--visualizer','kit']
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(a.gpu_index);env['PYTHONUNBUFFERED']='1';log=run/'logs/play.log'
    state.update({'status':'playing_and_recording','command':cmd,'started_utc':now(),'launch_gpu_snapshot':gpu(a.gpu_index)});save()
    with log.open('x') as f: child=subprocess.Popen(cmd,cwd=lab,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    last=-1;changed=time.monotonic();t0=time.monotonic()
    while child.poll() is None:
        snap=gpu(a.gpu_index);size=log.stat().st_size
        if size!=last:last=size;changed=time.monotonic()
        reason='total GPU memory crossed 30GB safety limit' if snap['used_mib']>a.memory_cap else ('playback exceeded 30 minutes' if time.monotonic()-t0>1800 else ('output stalled for 15 minutes' if time.monotonic()-changed>a.stall else ''))
        if reason:
            state['termination_reason']=reason;save()
            try:os.killpg(child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                child.wait()
            state['status']='stopped_by_guard';save();return 4
        state['last_gpu_snapshot']=snap;state['last_check_utc']=now();save();time.sleep(3)
    state['return_code']=child.returncode
    clips=list(run.rglob('*.mp4'));state['video_count']=len(clips);state['video_paths']=[str(c.relative_to(run)) for c in clips]
    state['status']='completed' if child.returncode==0 and clips else 'playback_failed';state['finished_utc']=now();save()
    return 0 if state['status']=='completed' else 5
if __name__=='__main__': raise SystemExit(main())

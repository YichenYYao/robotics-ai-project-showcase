#!/usr/bin/env python3
"""Run two extra held-out Go2 seeds after the RTX 5090 is idle; terminate only this evaluator on guard trips."""
import argparse,csv,json,os,signal,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
def gpu(i):
 rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines(),skipinitialspace=True))
 r=next(r for r in rows if int(r[0])==i)
 return {'index':i,'name':r[1],'used_mib':int(r[2]),'total_mib':int(r[3]),'utilization_percent':int(r[4])}
def main():
 p=argparse.ArgumentParser();p.add_argument('--project-dir',type=Path,required=True);p.add_argument('--isaaclab-dir',type=Path,required=True);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--gpu-index',type=int,default=0);p.add_argument('--seeds',type=int,nargs=2,default=[505,506]);p.add_argument('--memory-cap',type=int,default=30000);p.add_argument('--idle-memory',type=int,default=8000);p.add_argument('--idle-util',type=int,default=15);p.add_argument('--stall',type=int,default=900);a=p.parse_args()
 proj=a.project_dir.resolve();lab=a.isaaclab_dir.resolve();run=a.run_dir.resolve();run.mkdir(parents=True,exist_ok=False);(run/'logs').mkdir()
 state={'status':'waiting_for_gpu','created_utc':now(),'gpu_index':a.gpu_index,'seeds':a.seeds,'guard':{'max_total_mib':a.memory_cap,'idle_memory_mib':a.idle_memory,'idle_utilization_percent':a.idle_util,'stall_seconds':a.stall}}
 sp=run/'status.json'
 def save():sp.write_text(json.dumps(state,indent=2)+'\n')
 stable=0;start=time.monotonic()
 while time.monotonic()-start<24*3600:
  g=gpu(a.gpu_index);state['last_gpu_snapshot']=g;state['last_check_utc']=now();stable=stable+1 if g['used_mib']<=a.idle_memory and g['utilization_percent']<=a.idle_util else 0;state['stable_samples']=stable;save()
  if stable>=3:break
  time.sleep(30)
 else:state['status']='timed_out_waiting_for_gpu';save();return 2
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(a.gpu_index);env['PYTHONUNBUFFERED']='1';ck=run.parent/'guarded-go2-low-speed-20261214-seed44-2000it'/'output/model_final.pt'
 if not ck.is_file():state['status']='missing_checkpoint';save();return 3
 for seed in a.seeds:
  out=run/f'eval-seed-{seed}';log=run/'logs'/f'eval-seed-{seed}.log';cmd=[str(lab/'isaaclab.sh'),'-p',str(proj/'src/evaluate_go2_low_speed_all_envs.py'),'--checkpoint',str(ck),'--output',str(out),'--seed',str(seed),'--num-envs','16','--steps','500','--device','cuda:0','--visualizer','none'];state.update({'status':'evaluating','current_seed':seed,'command':cmd});save()
  with log.open('x') as f:c=subprocess.Popen(cmd,cwd=run,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  last=-1;changed=time.monotonic();t0=time.monotonic()
  while c.poll() is None:
   g=gpu(a.gpu_index);size=log.stat().st_size
   if size!=last:last=size;changed=time.monotonic()
   reason='GPU exceeds cap' if g['used_mib']>a.memory_cap else ('evaluation timeout' if time.monotonic()-t0>1800 else ('output stalled' if time.monotonic()-changed>a.stall else ''))
   if reason:
    state['termination_reason']=reason;save()
    try:os.killpg(c.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    try:c.wait(timeout=20)
    except subprocess.TimeoutExpired:
     try:os.killpg(c.pid,signal.SIGKILL)
     except ProcessLookupError:pass
     c.wait()
    state['status']='stopped_by_guard';save();return 4
   state['last_gpu_snapshot']=g;state['last_check_utc']=now();save();time.sleep(3)
  if c.returncode or not (out/'metrics.json').is_file():state['status']='evaluation_failed';state['return_code']=c.returncode;save();return 5
 state['status']='completed';state['finished_utc']=now();save();return 0
if __name__=='__main__':raise SystemExit(main())

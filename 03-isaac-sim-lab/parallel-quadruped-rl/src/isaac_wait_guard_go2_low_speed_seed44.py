#!/usr/bin/env python3
"""Wait for the prior Isaac run and a safe 5090 slot; train/evaluate a Go2 command curriculum."""
import argparse,csv,json,os,signal,subprocess,time
from datetime import datetime,timezone
from pathlib import Path

def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
def gpu(i):
 rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines(),skipinitialspace=True));r=next(r for r in rows if int(r[0])==i);return {'index':i,'name':r[1],'used_mib':int(r[2]),'total_mib':int(r[3]),'utilization_percent':int(r[4])}
def main():
 p=argparse.ArgumentParser();p.add_argument('--project-dir',type=Path,required=True);p.add_argument('--isaaclab-dir',type=Path,required=True);p.add_argument('--predecessor-status',type=Path,required=True);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--gpu-index',type=int,default=0);p.add_argument('--num-envs',type=int,default=256);p.add_argument('--iterations',type=int,default=500);p.add_argument('--seed',type=int,default=43);p.add_argument('--eval-seeds',type=int,nargs=2,default=[501,502]);p.add_argument('--max-total-mib',type=int,default=30000);p.add_argument('--idle-memory-mib',type=int,default=8000);p.add_argument('--idle-utilization',type=int,default=15);p.add_argument('--stall-seconds',type=int,default=900);a=p.parse_args()
 proj=a.project_dir.resolve();lab=a.isaaclab_dir.resolve();run=a.run_dir.resolve();run.mkdir(parents=True,exist_ok=False);(run/'logs').mkdir();sp=run/'status.json';log=run/'logs/watchdog.log'
 state={'status':'waiting_for_predecessor','created_utc':now(),'predecessor_status':str(a.predecessor_status),'gpu_index':a.gpu_index,'training':{'iterations':a.iterations,'num_envs':a.num_envs,'seed':a.seed,'task':'Isaac-Velocity-Flat-UnitreeGo2','curriculum':'Low speed: x 0.10-0.35 m/s, y +/-0.05 m/s, yaw +/-0.15 rad/s; upstream default reward weights'},'evaluation_seeds':a.eval_seeds,'guard':{'max_total_mib':a.max_total_mib,'stall_seconds':a.stall_seconds,'idle_memory_mib':a.idle_memory_mib,'idle_utilization_percent':a.idle_utilization}}
 def save():
  tmp=sp.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(sp)
 def note(s):
  with log.open('a') as f:f.write(f'[{now()}] {s}\n')
 save();started=time.monotonic();terminal={'completed','training_stopped_by_guard','training_failed','training_finished_checkpoint_missing','evaluation_failed','evaluation_stopped_by_guard','evaluation_metrics_missing','timed_out_waiting_for_gpu'}
 while time.monotonic()-started<24*3600:
  pred=json.loads(a.predecessor_status.read_text()) if a.predecessor_status.exists() else {};state['predecessor_current_status']=pred.get('status');save()
  if pred.get('status') in terminal:break
  time.sleep(20)
 else:state['status']='timed_out_waiting_for_predecessor';state['finished_utc']=now();save();return 2
 state['status']='waiting_for_gpu';save();stable=0
 while time.monotonic()-started<30*3600:
  g=gpu(a.gpu_index);state['last_gpu_snapshot']=g;state['last_check_utc']=now();idle=g['used_mib']<=a.idle_memory_mib and g['utilization_percent']<=a.idle_utilization;stable=stable+1 if idle else 0;state['stable_samples']=stable;save()
  if stable>=3:
   g=gpu(a.gpu_index)
   if g['used_mib']<=a.idle_memory_mib and g['utilization_percent']<=a.idle_utilization:break
   stable=0
  time.sleep(30)
 else:state['status']='timed_out_waiting_for_gpu';state['finished_utc']=now();save();return 2
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(a.gpu_index);env['PYTHONUNBUFFERED']='1';env['OMP_NUM_THREADS']='8';state['status']='training';state['launch_gpu_snapshot']=g;state['training_started_utc']=now();save();note('Safe RTX 5090 slot acquired; starting low-speed Go2 curriculum.')
 def monitored(label,cmd,timeout,logfile):
  with Path(logfile).open('x') as f:c=subprocess.Popen(cmd,cwd=run,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  last=-1;last_change=time.monotonic();start=time.monotonic()
  while c.poll() is None:
   g=gpu(a.gpu_index);sz=Path(logfile).stat().st_size
   if sz!=last:last=sz;last_change=time.monotonic()
   reason=''
   if g['used_mib']>a.max_total_mib:reason=f'GPU memory {g["used_mib"]} exceeds {a.max_total_mib} MiB'
   elif time.monotonic()-start>timeout:reason=f'{label} timeout'
   elif time.monotonic()-last_change>a.stall_seconds:reason=f'{label} stalled for {a.stall_seconds}s'
   if reason:
    note('Stopping only own process group: '+reason)
    try:os.killpg(c.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    try:c.wait(timeout=20)
    except subprocess.TimeoutExpired:
     try:os.killpg(c.pid,signal.SIGKILL)
     except ProcessLookupError:pass
     c.wait()
    return c.returncode or 124,reason
   state['last_gpu_snapshot']=g;state['last_check_utc']=now();save();time.sleep(3)
  return c.returncode,''
 train=[str(lab/'isaaclab.sh'),'-p',str(proj/'src/go2_low_speed_curriculum.py'),'--iterations',str(a.iterations),'--seed',str(a.seed),'--num-envs',str(a.num_envs),'--device','cuda:0','--visualizer','none'];state['training_command']=train;save();rc,reason=monitored('training',train,3*3600,run/'logs/train.log');state['training_return_code']=rc;state['training_finished_utc']=now()
 if rc:state['status']='training_stopped_by_guard' if reason else 'training_failed';state['termination_reason']=reason;save();return rc or 1
 cps=sorted(run.rglob('model_final.pt'))
 if not cps:state['status']='training_finished_checkpoint_missing';save();return 4
 ck=cps[-1];state['checkpoint']=str(ck);state['status']='evaluating';save()
 for seed in a.eval_seeds:
  out=run/f'eval-seed-{seed}';cmd=[str(lab/'isaaclab.sh'),'-p',str(proj/'src/evaluate_go2_low_speed.py'),'--checkpoint',str(ck),'--output',str(out),'--seed',str(seed),'--num-envs','16','--steps','500','--device','cuda:0','--visualizer','none'];state['current_eval_seed']=seed;save();rc,reason=monitored(f'evaluation-seed-{seed}',cmd,1800,run/'logs'/f'eval-seed-{seed}.log')
  if rc:state['status']='evaluation_stopped_by_guard' if reason else 'evaluation_failed';state['termination_reason']=reason;save();return rc or 1
  if not (out/'metrics.json').is_file():state['status']='evaluation_metrics_missing';save();return 5
 state['status']='completed';state['finished_utc']=now();save();note('Low-speed Go2 training and two held-out evaluations completed.');return 0
if __name__=='__main__':raise SystemExit(main())

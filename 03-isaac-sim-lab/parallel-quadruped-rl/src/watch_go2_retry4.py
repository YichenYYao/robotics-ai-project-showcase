#!/usr/bin/env python3
import csv,datetime,json,os,signal,subprocess,time
from pathlib import Path
P=Path(__file__).resolve().parents[1]
RUN=P/'runs/play-go2-low-speed-seed507-video-retry4-20261214'
CHECKPOINT=P/'runs/play-go2-low-speed-seed507-video-retry3-20261214/checkpoint/model_final.pt'
SCRIPT=P/'src/play_go2_low_speed_record_video_retry4.py'
ISAAC=Path.home()/'robotics/IsaacLab/isaaclab.sh'
STATE=RUN/'status.json'; LOG=RUN/'run.log'; OUT=RUN/'output'
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def gpu():
 rows=list(csv.reader(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines(),skipinitialspace=True)); r=rows[0]
 return {'index':0,'name':'NVIDIA GeForce RTX 5090','used_mib':int(r[0]),'total_mib':int(r[1]),'utilization_percent':int(r[2])}
d={'status':'waiting_for_gpu','created_utc':now(),'device':'RTX 5090 physical GPU 0','evaluation_seed':507,'steps':500,'idle_gate_mib':8000,'idle_utilization_percent':15,'stable_samples_required':3,'card_memory_hard_limit_mib':30000,'stall_limit_seconds':900,'run_directory':str(RUN)}
def save():
 STATE.parent.mkdir(parents=True,exist_ok=True);STATE.write_text(json.dumps(d,indent=2)+'\n')
def main():
 if RUN.exists(): raise SystemExit('refusing existing run directory '+str(RUN))
 if not CHECKPOINT.is_file(): d.update(status='failed',reason='seed507 checkpoint missing');save();return 2
 RUN.mkdir(parents=True);OUT.mkdir();save();start=time.monotonic();stable=0
 while time.monotonic()-start<48*3600:
  g=gpu();d['last_gpu_snapshot']=g;stable=stable+1 if g['used_mib']<=8000 and g['utilization_percent']<=15 else 0;d['stable_idle_samples']=stable;save()
  if stable>=3: break
  time.sleep(30)
 else:d.update(status='timed_out_waiting_for_gpu',finished_utc=now());save();return 3
 env=os.environ.copy();env.update({'CUDA_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','SDL_VIDEODRIVER':'dummy','WANDB_MODE':'disabled'})
 cmd=[str(ISAAC),'-p',str(SCRIPT),'--checkpoint',str(CHECKPOINT),'--output_dir',str(OUT),'--num_envs','1','--seed','507','--device','cuda:0','--video','--video_length','500','--video_interval','0','--visualizer','kit']
 d.update(status='recording',started_utc=now(),command=cmd);save();last_change=time.monotonic();last_size=-1
 with LOG.open('w') as f: proc=subprocess.Popen(cmd,cwd=P,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 while proc.poll() is None:
  g=gpu();d['last_gpu_snapshot']=g
  if g['used_mib']>30000:
   d.update(status='stopped_card_memory_guard',reason='RTX 5090 total memory exceeded 30000 MiB; stopped only this run');save();os.killpg(proc.pid,signal.SIGTERM);time.sleep(5)
   if proc.poll() is None: os.killpg(proc.pid,signal.SIGKILL)
   break
  size=LOG.stat().st_size if LOG.exists() else 0
  if size!=last_size:last_size=size;last_change=time.monotonic()
  if time.monotonic()-last_change>900:
   d.update(status='stopped_stalled',reason='run log unchanged for 900 seconds; stopped only this run');save();os.killpg(proc.pid,signal.SIGTERM);time.sleep(5)
   if proc.poll() is None: os.killpg(proc.pid,signal.SIGKILL)
   break
  save();time.sleep(10)
 rc=proc.wait();mp4=list(OUT.rglob('*.mp4'));valid=bool(mp4) and all(x.stat().st_size>100000 for x in mp4)
 d.update(return_code=rc,finished_utc=now())
 if d['status']=='recording':d['status']='completed' if rc==0 and valid else 'playback_failed';d['video_files']=[{'path':str(x.relative_to(RUN)),'bytes':x.stat().st_size} for x in mp4]
 save();return 0 if d['status']=='completed' else 4
if __name__=='__main__':raise SystemExit(main())

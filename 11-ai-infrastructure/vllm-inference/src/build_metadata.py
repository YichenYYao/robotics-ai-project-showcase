#!/usr/bin/env python3
"""Build relative-path project metadata and a hash-verified web asset package."""
import hashlib, json, shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/gmu-3090-transformers-run-04'
def dump(p,obj): p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
d=json.load(open(RUN/'benchmark.json')); health=d['health_after_benchmark']; groups=d['concurrency_groups']
samples=list(__import__('csv').DictReader(open(RUN/'resource-samples.csv')))
free=[int(s['rtx3090_free_mib']) for s in samples]
metrics={
 'model':'Qwen/Qwen2.5-0.5B-Instruct','model_revision':'7ae557604adf67be50417f59c2c2f167def9a775',
 'framework':'Hugging Face Transformers 5.10.4 + FastAPI 0.139.2','dtype':'float16',
 'device':'NVIDIA GeForce RTX 3090 (physical GPU index 1)','model_parameter_bytes':health['parameter_bytes'],
 'model_weights_decimal_mb':health['parameter_bytes']/1e6,'model_load_seconds':health['load_seconds'],
 'torch_peak_allocated_mib':health['peak_allocated_bytes']/1048576,
 'torch_peak_reserved_mib':health['peak_reserved_bytes']/1048576,
 'pytorch_allocator_fraction_cap':0.15,'pytorch_allocator_cap_mib':24576*0.15,
 'measured_requests':sum(g['requests'] for g in groups),'warmup_requests':1,
 'max_new_tokens':16,'requests_per_concurrency':4,'concurrency_groups':groups,
 'rtx3090_free_mib_at_launch':int(samples[0]['rtx3090_free_mib']),
 'rtx3090_min_sampled_free_mib':min(free),'rtx3090_free_mib_after_run':int(RUN.joinpath('guard.log').read_text().split('final_free_mib=')[-1].strip()),
 'watchdog_free_floor_mib':8192,'watchdog_max_runtime_seconds':600,
 'watchdog_result':'PASS','guard_samples':samples,
 'run_history':[
  {'run':'gmu-3090-transformers-run-01','result':'Failed before model load: Transformers required Accelerate because the first implementation used device_map. No GPU load was started.'},
  {'run':'gmu-3090-transformers-run-02','result':'Successful first benchmark; source corrected to CPU-load then move the small model to GPU, avoiding a new dependency.'},
  {'run':'gmu-3090-transformers-run-03','result':'Successful repeat with PyTorch peak allocator counters.'},
  {'run':'gmu-3090-transformers-run-04','result':'Canonical successful benchmark with per-card memory watchdog samples and PyTorch peak counters.'}
 ]
}
dump(ROOT/'metrics.json',metrics)
env={
 'execution_location':'GMU workstation','operating_system':'Ubuntu 24.04.5 LTS',
 'python':'3.12.16','device':'NVIDIA GeForce RTX 3090','physical_gpu_index':1,
 'gpu_memory_total_mib':24576,'cuda_runtime':'13.0','nvidia_driver':'580.178.04',
 'pytorch':'2.11.0+cu130','transformers':'5.10.4','fastapi':'0.139.2','uvicorn':'0.29.0','ffmpeg':'6.1.1-3ubuntu5',
 'model':'Qwen/Qwen2.5-0.5B-Instruct','model_revision':'7ae557604adf67be50417f59c2c2f167def9a775',
 'model_source':'Existing local Hugging Face cache; weights are not redistributed in this project.',
 'execution_device':'CUDA on RTX 3090; physical 5090 was not selected.',
 'python_environment':'Reused the existing workstation Isaac Lab Python environment; no package installation was needed for the successful runs.',
 'benchmark_run':'results/gmu-3090-transformers-run-04/benchmark.json'
}
dump(ROOT/'environment.json',env)
captions=json.load(open(ROOT/'media/screenshot-captions.json'))
project={
 'id':'vllm-inference','category':'11-ai-infrastructure','title':'Qwen2.5-0.5B Streaming Inference Service',
 'subtitle':'Bounded-memory Transformers and FastAPI on RTX 3090',
 'shortDescription':'A local streamed chat API serves Qwen2.5-0.5B-Instruct and measures throughput, first-content latency, request latency, and GPU memory under bounded concurrency.',
 'description':'A pretrained Qwen model is served through a loopback-only FastAPI endpoint using Hugging Face Transformers. The benchmark sends fixed-length streamed requests at concurrency 1, 2, and 4. This implementation uses Transformers as an alternative inference framework; it is not a vLLM run.',
 'technicalObjectives':['Serve a cached language model through an OpenAI-shaped streaming chat API.','Measure real client-observed first-content time, request latency, and aggregate token throughput.','Run on RTX 3090 with per-card free-memory and per-process allocator guardrails.'],
 'techStack':['Python 3.12.16','PyTorch 2.11.0+cu130','Transformers 5.10.4','FastAPI 0.139.2','Uvicorn 0.29.0','CUDA 13.0','FFmpeg 6.1.1'],
 'implementation':'A serialized generation lock protects the shared GPU. The server streams TextIteratorStreamer output as SSE. The client measures first-content time, end-to-end latency, generated tokens/s, and requests/s. A separate shell watchdog monitors physical GPU 1 free memory and PyTorch peak allocated/reserved bytes.',
 'experimentalSetup':{'execution':'GMU workstation','operatingSystem':'Ubuntu 24.04.5 LTS','device':'NVIDIA GeForce RTX 3090','physicalGpuIndex':1,'gpuMemoryMiB':24576,'cuda':'13.0','driver':'580.178.04','python':'3.12.16','frameworks':{'pytorch':'2.11.0+cu130','transformers':'5.10.4','fastapi':'0.139.2','uvicorn':'0.29.0','ffmpeg':'6.1.1-3ubuntu5'},'modelRevision':'7ae557604adf67be50417f59c2c2f167def9a775','allocatorFractionCap':0.15,'watchdogFreeMemoryFloorMiB':8192},
 'results':'Run 04 completed 12 measured requests and one warm-up. At concurrency 1/2/4, aggregate output throughput was 53.65/56.70/62.43 generated tokens/s, mean first-content time was 56/272/422 ms, and p95 request latency was 339/586/1024 ms. PyTorch peak allocated/reserved memory was 962/1016 MiB. Lowest sampled RTX 3090 free memory was 14,430 MiB; the 8,192 MiB watchdog floor was not crossed.',
 'metricsPath':'metrics.json','metrics':metrics,
 'coverImage':'media/cover.webp','demoVideo':'media/demo.mp4',
 'screenshots':[{'png':x['png'],'webp':x['webp'],'thumbnail':x['thumbnail'],'caption':x['caption']} for x in captions],
 'screenshotCaptions':[x['caption'] for x in captions],
 'charts':['media/charts/throughput.png','media/charts/latency.png','media/charts/gpu-memory.png'],
 'sourceCodePath':'src/server.py','documentationPath':'README.md','webAssetsPath':'web-assets','webAssetManifest':'web-assets/asset-manifest.json','status':'Completed',
 'executionMode':['Custom Implementation','Pretrained Model Inference'],
 'attribution':'See sources.md. Qwen2.5-0.5B-Instruct is Apache-2.0; Transformers is Apache-2.0; FastAPI is MIT; this project source is MIT.',
 'originalRepository':'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct',
 'license':'Project code: MIT; model: Apache-2.0; see sources.md for dependencies.',
 'environment':env,
 'limitations':['This uses Transformers and FastAPI, not vLLM.','Only four requests were measured at each concurrency level.','Requests are serialized; continuous batching is not implemented.','The model is a small pretrained instruction model; no training or quality evaluation is included.','The demo video is an 18-second static evidence-card montage, not a live screen recording.','Shared GPU jobs cause fluctuations in whole-card free-memory readings.']
}
dump(ROOT/'project.json',project)

# Build a site handoff with only reproducible, hash-listed relative assets.
web=ROOT/'web-assets'
web.mkdir(parents=True,exist_ok=True)
files=[]
def copy(src,rel,purpose):
 src=ROOT/src if isinstance(src,str) else src
 dst=web/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
 b=dst.read_bytes();files.append({'path':str(rel).replace('\\','/'),'type':dst.suffix.lstrip('.'),'purpose':purpose,'size_bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'coordinate_frame':None,'units':None,'sampling_rate_hz':None,'source':'See sources.md','license':'See sources.md','execution_mode':'Custom Implementation; Pretrained Model Inference','verified':True})
for src,rel in [('project.json','metadata/project.json'),('metrics.json','metadata/metrics.json'),('environment.json','metadata/environment.json'),('README.md','metadata/README.md'),('technical-notes.md','metadata/technical-notes.md'),('reproduction.md','metadata/reproduction.md'),('sources.md','metadata/sources.md')]: copy(ROOT/src,Path(rel),'Project metadata and documentation')
copy(ROOT/'project.json',Path('project.json'),'Website project metadata')
copy(ROOT/'media/screenshot-captions.json','metadata/screenshot-captions.json','Screenshot descriptions')
copy(ROOT/'media/cover.webp','cover.webp','Project cover derived from measured runtime screenshot')
for p in sorted((ROOT/'media/screenshots').glob('*.webp')): copy(p,Path('screenshots')/p.name,'Website-optimized screenshot')
for p in sorted((ROOT/'media/thumbnails').glob('*.webp')): copy(p,Path('thumbnails')/p.name,'Screenshot thumbnail')
for p in sorted((ROOT/'media/charts').glob('*')): copy(p,Path('charts')/p.name,'Chart from measured run 04')
copy(RUN/'benchmark.json','data/benchmark.json','Raw benchmark output from workstation run 04')
copy(ROOT/'configs/benchmark.json','data/benchmark-config.json','Fixed benchmark configuration')
copy(RUN/'resource-samples.csv','data/resource-samples.csv','Per-card resource samples from run 04')
copy(RUN/'guard.log','data/guard.log','Watchdog result from run 04')
copy(ROOT/'media/demo.mp4','videos/demo.mp4','H.264 evidence-card montage; static slides from actual measured output')
for p in sorted((ROOT/'src').iterdir()):
 if p.is_file() and p.suffix in ('.py','.sh'): copy(p,Path('source')/p.name,'Reproducibility source code')
dump(web/'project.json',project)
manifest={'projectName':project['title'],'projectId':project['id'],'category':project['category'],'status':'Completed','executionMode':project['executionMode'],'source':'See sources.md','license':project['license'],'verified':True,'coordinateFrame':None,'units':'Latency in seconds; throughput in generated tokens per second; memory in MiB','samplingRateHz':None,'jointNames':[],'jointOrder':[],'rotationRepresentation':None,'knownLimitations':project['limitations'],'files':files}
dump(web/'asset-manifest.json',manifest)
print(json.dumps({'project':'project.json','assets':len(files),'screenshots':len(captions),'status':project['status']},indent=2))

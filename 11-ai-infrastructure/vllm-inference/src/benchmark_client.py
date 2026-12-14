#!/usr/bin/env python3
"""Benchmark streamed OpenAI-shaped API calls at fixed generation length."""
import argparse, concurrent.futures, json, math, time, urllib.request
from pathlib import Path

P = argparse.ArgumentParser()
P.add_argument('--url', default='http://127.0.0.1:8765')
P.add_argument('--out', type=Path, required=True)
P.add_argument('--repeats', type=int, default=4)
a=P.parse_args()
prompts=[
 'In one sentence, explain why a robot needs a collision map.',
 'In one sentence, describe proportional feedback control.',
 'In one sentence, what does a depth camera measure?',
 'In one sentence, explain how a robot follows a planned path.',
]
def get_health():
    with urllib.request.urlopen(a.url+'/health', timeout=180) as r:return json.load(r)
def request(i):
    body=json.dumps({'model':'Qwen2.5-0.5B-Instruct','messages':[{'role':'user','content':prompts[i%len(prompts)]}],
                     'max_tokens':16,'stream':True}).encode()
    req=urllib.request.Request(a.url+'/v1/chat/completions',data=body,headers={'Content-Type':'application/json'})
    t0=time.perf_counter(); ttft=None; chunks=0; token_count=0; text=[]
    with urllib.request.urlopen(req, timeout=120) as r:
        for raw in r:
            line=raw.decode('utf-8',errors='replace').strip()
            if not line.startswith('data: '): continue
            payload=line[6:]
            if payload=='[DONE]': continue
            event=json.loads(payload)
            choices=event.get('choices',[])
            if choices and choices[0].get('delta',{}).get('content'):
                if ttft is None: ttft=time.perf_counter()-t0
                chunks+=1; text.append(choices[0]['delta']['content'])
            token_count=max(token_count,int(event.get('usage',{}).get('completion_tokens',0)))
    end=time.perf_counter()
    return {'request_id':i,'ttft_seconds':ttft,'wall_seconds':end-t0,'generated_tokens':token_count,
            'stream_chunks':chunks,'tokens_per_second':token_count/max(end-t0,1e-9),'text':''.join(text)}
health=get_health(); rows=[]; groups=[]
warm=request(-1); warm['warmup']=True; rows.append(warm)
for concurrency in (1,2,4):
    start=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        batch=list(pool.map(request,range(a.repeats)))
    elapsed=time.perf_counter()-start
    lat=sorted(x['wall_seconds'] for x in batch)
    groups.append({'concurrency':concurrency,'requests':len(batch),'wall_seconds':elapsed,
      'requests_per_second':len(batch)/elapsed,
      'aggregate_generated_tokens_per_second':sum(x['generated_tokens'] for x in batch)/elapsed,
      'mean_request_latency_seconds':sum(lat)/len(lat),
      'p95_request_latency_seconds':lat[max(0,math.ceil(.95*len(lat))-1)],
      'mean_time_to_first_byte_with_content_seconds':sum(x['ttft_seconds'] for x in batch)/len(batch)})
    rows.extend(batch)
post_health=get_health()
a.out.parent.mkdir(parents=True,exist_ok=True)
a.out.write_text(json.dumps({'model':'Qwen2.5-0.5B-Instruct','framework':'Transformers + FastAPI','api':'OpenAI-shaped /v1/chat/completions','device':health['device'],'warmup':warm,'health_after_model_load':health,'health_after_benchmark':post_health,'concurrency_groups':groups,'requests':rows},indent=2)+'\n')
print(json.dumps({'health_after_benchmark':post_health,'groups':groups,'raw_result':'benchmark.json'},indent=2))

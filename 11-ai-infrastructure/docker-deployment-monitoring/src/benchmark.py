"""Run a small, fixed-condition CPU inference benchmark against the container."""
import concurrent.futures,json,time,urllib.request
from pathlib import Path
BASE='http://127.0.0.1:18080'
PROMPT='Explain briefly why collision count is a useful robotics navigation metric.'
def call(i):
 data=json.dumps({'prompt':PROMPT,'max_new_tokens':16}).encode();req=urllib.request.Request(BASE+'/generate',data=data,headers={'Content-Type':'application/json'})
 t=time.perf_counter()
 with urllib.request.urlopen(req,timeout=180) as r: obj=json.loads(r.read())
 obj['request_id']=i;obj['client_latency_s']=round(time.perf_counter()-t,4);return obj
if __name__=='__main__':
 out=Path('results');out.mkdir(exist_ok=True)
 # Three sequential requests provide a warm service sample; two concurrent requests
 # form a separate small concurrency check and are never merged with sequential stats.
 sequential=[call(i) for i in range(1,4)]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool: concurrent_results=list(pool.map(call,[4,5]))
 result={'condition':'CPU-only; batch size 1 per request; max_new_tokens=16; fixed prompt; first 3 sequential after warmup, next 2 in parallel','sequential':sequential,'concurrent_two':concurrent_results,'summary':{'sequential_mean_tokens_per_second':sum(x['tokens_per_second'] for x in sequential)/len(sequential),'sequential_mean_latency_s':sum(x['client_latency_s'] for x in sequential)/len(sequential),'concurrent_mean_latency_s':sum(x['client_latency_s'] for x in concurrent_results)/len(concurrent_results),'total_requests':5,'concurrency':2}}
 (out/'benchmark.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result['summary'],indent=2))

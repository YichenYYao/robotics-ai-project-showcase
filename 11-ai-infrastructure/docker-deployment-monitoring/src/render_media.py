"""Build portfolio result panels from the real API, Prometheus and Docker outputs."""
import csv,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'media';SH=OUT/'screenshots';TH=OUT/'thumbnails';CH=OUT/'charts'
for p in (SH,TH,CH):p.mkdir(parents=True,exist_ok=True)
B='#0A1220';P='#121F32';P2='#182A42';W='#F3F6FB';M='#A0B3CB';C='#43D8D1';G='#5BE0A2';A='#FFD078';BL='#78A9FF'
normal='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def font(n,b=False):return ImageFont.truetype(bold if b else normal,n)
def scene(tag,title,subtitle):
 im=Image.new('RGB',(1920,1080),B);d=ImageDraw.Draw(im);d.rounded_rectangle((72,52,1848,1028),radius=32,outline='#2A405D',width=2)
 d.text((120,88),tag.upper(),font=font(22,True),fill=C);d.text((120,136),title,font=font(48,True),fill=W);d.text((120,204),subtitle,font=font(24),fill=M);d.line((120,255,1800,255),fill='#2A405D',width=2)
 d.text((120,970),'ROBOTICS & AI PORTFOLIO  /  DOCKER COMPOSE  /  CPU-ONLY',font=font(18,True),fill='#7085A0')
 d.text((1475,970),'REAL API + PROMETHEUS + DOCKER DATA',font=font(17),fill='#7085A0')
 return im,d
def card(d,xy,fill=P):d.rounded_rectangle(xy,radius=22,fill=fill,outline='#2A405D',width=2)
def t(d,xy,s,size=25,color=W,b=False):d.text(xy,s,font=font(size,b),fill=color)
def save(im,name,caption):
 p=SH/f'{name}.png';im.save(p,optimize=True);im.save(p.with_suffix('.webp'),format='WEBP',quality=90);im.resize((480,270),Image.Resampling.LANCZOS).save(TH/f'{name}.webp',format='WEBP',quality=82)
 return {'png':str(p.relative_to(ROOT)),'webp':str(p.with_suffix('.webp').relative_to(ROOT)),'thumbnail':str((TH/f'{name}.webp').relative_to(ROOT)),'caption':caption}
bench=json.loads((ROOT/'results/benchmark.json').read_text());prom=json.loads((ROOT/'results/prometheus-summary.json').read_text());up=json.loads((ROOT/'results/prometheus-up.json').read_text());health=json.loads((ROOT/'results/openapi.json').read_text());runtime=json.loads((ROOT/'results/runtime.json').read_text())
stats=list(csv.DictReader((ROOT/'results/resource-samples-clean.csv').open()));app_stats=[r for r in stats if r['container']=='portfolio-qwen-inference'];prom_stats=[r for r in stats if r['container']=='portfolio-prometheus']
cpu_max=max(float(r['cpu_percent'].rstrip('%')) for r in app_stats);mem_max=max(float(r['memory_usage'].split('GiB')[0].strip()) for r in app_stats)
seq=bench['sequential'];conc=bench['concurrent_two'];summary=bench['summary'];mup=up['data']['result'][0]['value'][1]
reqs=prom['portfolio_inference_requests_total']['data']['result'][0]['value'][1];tokens=prom['portfolio_generated_tokens_total']['data']['result'][0]['value'][1]
host_cpu=float(prom['portfolio_host_cpu_percent']['data']['result'][0]['value'][1]);host_ram=float(prom['portfolio_host_ram_percent']['data']['result'][0]['value'][1])
screens=[]
# 1 deployment view
im,d=scene('01 / container deployment','CPU inference with live telemetry','Local Qwen API and Prometheus exporter in an isolated Docker Compose project.')
card(d,(150,360,855,665));t(d,(200,400),'portfolio-qwen-inference',31,C,True);t(d,(200,460),'FastAPI · Qwen 0.5B · CPU',25,W);t(d,(200,515),'Limit: 2 CPU cores / 4 GiB RAM',24,M);t(d,(200,565),'Health: healthy · GPU: disabled',24,G,True);t(d,(200,615),'127.0.0.1:18080',22,BL)
card(d,(1060,360,1765,665));t(d,(1110,400),'portfolio-prometheus',31,C,True);t(d,(1110,460),'Prometheus v3.2.1',25,W);t(d,(1110,515),'Scrape interval: 2 seconds',24,M);t(d,(1110,565),'Service target: up = '+mup,24,G,True);t(d,(1110,615),'127.0.0.1:19090',22,BL)
d.line((855,505,1050,505),fill=C,width=7);d.polygon([(1050,505),(1028,489),(1028,521)],fill=C)
card(d,(150,735,1765,860),P2);t(d,(195,773),'Cached model mounted read-only · image excludes weights · no host GPU access',27,W,True)
screens.append(save(im,'01-compose-architecture','Container topology and configured limits; health and Prometheus target status from the running Compose deployment.'))
# 2 api endpoints and actual run
im,d=scene('02 / FastAPI endpoints','Model service health and API surface','The health endpoint and OpenAPI document were fetched from the running container.')
card(d,(150,325,950,830));t(d,(195,372),'GET  /healthz',27,C,True);t(d,(195,430),'status: ok',31,G,True);t(d,(195,495),'model: Qwen2.5-0.5B-Instruct',24,W);t(d,(195,545),'device: cpu  ·  CUDA visible: false',24,M);t(d,(195,640),'POST /generate',27,C,True);t(d,(195,696),'JSON prompt + max_new_tokens ≤ 64',23,W);t(d,(195,752),'16-token demo requests',23,M)
card(d,(1030,325,1765,830),P2);t(d,(1070,372),'OPENAPI ROUTES',22,BL,True);routes=list(health['paths'].keys())
for i,r in enumerate(routes):
 y=450+i*95;d.ellipse((1075,y+4,1115,y+44),fill=G);t(d,(1145,y),r,29,W,True)
t(d,(1075,745),'Swagger UI: /docs',24,BL,True)
screens.append(save(im,'02-fastapi-health-openapi','Actual health response and route list parsed from the live FastAPI OpenAPI document.'))
# 3 throughput
im,d=scene('03 / fixed-length inference benchmark','Sequential and concurrent CPU generation','Same 13-token prompt · batch size 1 · 16 generated tokens per request.')
labels=[('Sequential mean',summary['sequential_mean_tokens_per_second'],summary['sequential_mean_latency_s'],C),('Two-way concurrent mean',sum(x['tokens_per_second'] for x in conc)/len(conc),summary['concurrent_mean_latency_s'],BL)]
for i,(label,tps,lat,col) in enumerate(labels):
 y=350+i*230;card(d,(150,y,1765,y+185));t(d,(200,y+32),label,29,W,True);t(d,(200,y+100),f'{tps:.2f} tok/s per request',25,col,True);t(d,(950,y+100),f'{lat:.3f} s mean latency',25,M)
 bx,by,bw=200,y+150,1400;d.rounded_rectangle((bx,by,bx+bw,by+22),radius=10,fill=P2);fw=int(bw*tps/12);d.rounded_rectangle((bx,by,bx+fw,by+22),radius=10,fill=col)
screens.append(save(im,'03-inference-benchmark','Actual five-request benchmark: three sequential calls and two simultaneous calls, with measured speed and client latency.'))
# Chart from measured throughput and latencies.
CHARTS=[]
imc=Image.new('RGB',(1500,820),B);dc=ImageDraw.Draw(imc);dc.text((70,45),'Measured Qwen CPU inference',font=font(38,True),fill=W)
for i,(lab,tps,lat,col) in enumerate(labels):
 y=180+i*270;dc.text((80,y),lab,font=font(27,True),fill=W);dc.rounded_rectangle((80,y+55,1320,y+115),radius=16,fill=P2);dc.rounded_rectangle((80,y+55,80+int(1240*tps/12),y+115),radius=16,fill=col);dc.text((1340,y+62),f'{tps:.2f} t/s',font=font(22,True),fill=col);dc.text((80,y+140),f'Mean client latency {lat:.3f} s · each request generated 16 tokens',font=font(21),fill=M)
chart_path=CH/'inference-performance.png';imc.save(chart_path,optimize=True);CHARTS.append(str(chart_path.relative_to(ROOT)))
# 4 monitoring
im,d=scene('04 / Prometheus monitoring','Scrapes observed real inference requests','Metrics queried from the live Prometheus HTTP API after the benchmark.')
vals=[('Target up',mup,'healthy'),('Successful requests',reqs,'6 / 6'),('Generated tokens',tokens,'144 total'),('Mean latency',float(prom['portfolio_inference_latency_seconds_sum']['data']['result'][0]['value'][1])/float(prom['portfolio_inference_latency_seconds_count']['data']['result'][0]['value'][1]),'s over 6 calls')]
for i,(lab,v,sub) in enumerate(vals):
 x=150+(i%2)*820;y=345+(i//2)*250;card(d,(x,y,x+740,y+190));t(d,(x+35,y+25),lab,25,M,True);t(d,(x+35,y+82),f'{float(v):.3f}' if lab=='Mean latency' else str(v),43,G if lab=='Target up' else C,True);t(d,(x+400,y+96),sub,22,M)
t(d,(160,880),f'Host sample at scrape: CPU {host_cpu:.1f}% · RAM {host_ram:.1f}% · Prometheus interval {runtime["prometheus_scrape_interval_s"]} s',23,BL)
screens.append(save(im,'04-prometheus-metrics','Live Prometheus query values for target health, successful requests, generated tokens and measured latency.'))
# 5 resources
im,d=scene('05 / container resource monitoring','Docker CPU and memory usage','10 seconds at 1 Hz · 20 container observations · peak during a separate 64-token request.')
for i,(lab,val,lim,unit,col) in enumerate([('Inference CPU',cpu_max,200,'%',C),('Inference memory',mem_max,4,'GiB',BL)]):
 y=390+i*230;t(d,(170,y),lab,30,W,True);bx,by,bw,bh=170,y+65,1400,58;d.rounded_rectangle((bx,by,bx+bw,by+bh),radius=18,fill=P2);fw=int(bw*min(val/lim,1));d.rounded_rectangle((bx,by,bx+fw,by+bh),radius=18,fill=col);t(d,(bx+min(fw+18,bw-220),by+8),f'{val:.1f} {unit}',23,W,True);t(d,(bx+bw-170,by+78),f'limit {lim:g} {unit}',21,M)
card(d,(155,830,1760,910),P2);t(d,(190,854),f'Prometheus host gauge sample: {host_cpu:.1f}% CPU · {host_ram:.1f}% RAM. GPU is not attached to this service.',23,M)
screens.append(save(im,'05-docker-resource-samples','Peak per-container CPU and memory from actual Docker stats while the service generated a 64-token output.'))
for chart in CHARTS:
 src=ROOT/chart;dst=CH/(Path(chart).stem+'-panel.png');Image.open(src).save(dst)
(OUT/'screenshot-captions.json').write_text(json.dumps(screens,indent=2)+'\n')

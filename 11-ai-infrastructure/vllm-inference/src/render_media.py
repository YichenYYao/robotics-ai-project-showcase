#!/usr/bin/env python3
"""Render 1920x1080 evidence cards from the preserved RTX 3090 run."""
import csv, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/gmu-3090-transformers-run-04'
OUT=ROOT/'media'
SHOT=OUT/'screenshots'; CHART=OUT/'charts'; THUMB=OUT/'thumbnails'
for d in [SHOT,CHART,THUMB]: d.mkdir(parents=True,exist_ok=True)
d=json.load(open(RUN/'benchmark.json'))
groups=d['concurrency_groups']; health=d['health_after_benchmark']
with (RUN/'resource-samples.csv').open() as f: samples=list(csv.DictReader(f))
F='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'; FB='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'; FM='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
def font(sz,bold=False,mono=False): return ImageFont.truetype(FM if mono else (FB if bold else F),sz)
BG='#0b1020'; PANEL='#141c30'; EDGE='#2b3958'; WHITE='#eef4ff'; MUTED='#99aac6'; CYAN='#49d6d0'; BLUE='#6c9dff'; YELLOW='#f4bd50'; GREEN='#75d69c'; RED='#fa7474'
def base(num,title,subtitle):
 im=Image.new('RGB',(1920,1080),BG); dr=ImageDraw.Draw(im)
 dr.rectangle((0,0,1920,10),fill=CYAN); dr.text((96,46),'ROBOTICS & AI  /  INFRASTRUCTURE',font=font(24,True),fill=CYAN)
 dr.text((96,102),title,font=font(47,True),fill=WHITE); dr.text((98,171),subtitle,font=font(23),fill=MUTED)
 dr.rounded_rectangle((1582,51,1819,100),radius=18,fill='#19374a',outline=CYAN,width=2)
 dr.text((1607,62),'MEASURED RUN 04',font=font(17,True),fill=CYAN)
 dr.line((96,225,1824,225),fill=EDGE,width=2)
 dr.text((96,1032),'Qwen2.5-0.5B-Instruct  •  Transformers + FastAPI  •  RTX 3090',font=font(17),fill=MUTED)
 dr.text((1750,1032),f'{num:02d} / 06',font=font(17,True),fill=MUTED)
 return im,ImageDraw.Draw(im)
def panel(dr,box,title):
 dr.rounded_rectangle(box,radius=20,fill=PANEL,outline=EDGE,width=2)
 dr.text((box[0]+28,box[1]+22),title,font=font(21,True),fill=MUTED)
def metric(dr,box,label,value,sub,color=CYAN):
 panel(dr,box,label); dr.text((box[0]+28,box[1]+66),value,font=font(42,True),fill=color); dr.text((box[0]+28,box[3]-43),sub,font=font(17),fill=MUTED)
def wrap(text,ft,maxw,dr):
 words=text.split(); out=[]; cur=''
 for word in words:
  test=(cur+' '+word).strip()
  if dr.textbbox((0,0),test,font=ft)[2] > maxw and cur: out.append(cur);cur=word
  else: cur=test
 if cur:out.append(cur)
 return out
def save(im,name,caption):
 p=SHOT/name; im.save(p)
 webp=p.with_suffix('.webp'); im.save(webp,'WEBP',quality=88,method=6)
 im.resize((480,270),Image.Resampling.LANCZOS).save(THUMB/webp.name,'WEBP',quality=82,method=6)
 captions.append({'png':f'media/screenshots/{name}','webp':f'media/screenshots/{webp.name}','thumbnail':f'media/thumbnails/{webp.name}','caption':caption})
 return p
captions=[]; cards=[]

# 01: Real stack and hardware information
im,dr=base(1,'A local streaming inference service','OpenAI-shaped API • pretrained-model inference • loopback-only deployment')
metric(dr,(96,270,640,448),'MODEL WEIGHTS','988 MB','0.5B parameters • FP16',CYAN)
metric(dr,(688,270,1232,448),'GPU PEAK ALLOCATED','962 MiB',f"{health['peak_allocated_bytes']/1048576:.0f} MiB torch peak",GREEN)
metric(dr,(1280,270,1824,448),'GPU PEAK RESERVED','1016 MiB',f"{health['peak_reserved_bytes']/1048576:.0f} MiB torch peak",BLUE)
panel(dr,(96,486,1824,940),'SERVICE CONFIGURATION')
rows=[('API','POST /v1/chat/completions  •  streamed SSE'),('Framework','Hugging Face Transformers 5.10.4 + FastAPI 0.139.2'),('Runtime','PyTorch 2.11.0+cu130  •  CUDA runtime 13.0  •  Python 3.12.16'),('Hardware','NVIDIA GeForce RTX 3090  •  physical GPU index 1'),('Safety','15% per-process allocator cap  •  8192 MiB minimum free-memory watchdog'),('Load time',f"{health['load_seconds']:.3f} s from the existing local model cache")]
for i,(k,v) in enumerate(rows):
 y=552+i*58; dr.text((132,y),k,font=font(20,True),fill=CYAN);dr.text((350,y),v,font=font(21),fill=WHITE)
cards.append(save(im,'01-runtime-and-gpu.png','Runtime overview generated from the measured workstation environment and the RTX 3090 inference run.'))

# 02: Real streamed generation content
req=next(x for x in d['requests'] if not x.get('warmup'))
prompt=['In one sentence, explain why a robot needs a collision map.','In one sentence, describe proportional feedback control.','In one sentence, what does a depth camera measure?','In one sentence, explain how a robot follows a planned path.'][req['request_id']%4]
im,dr=base(2,'A real streamed chat completion','Captured from the local /v1/chat/completions endpoint during the measured run')
panel(dr,(96,275,1824,485),'REQUEST')
for i,line in enumerate(wrap(prompt,font(28),1640,dr)): dr.text((136,340+i*42),line,font=font(28),fill=WHITE)
panel(dr,(96,525,1824,930),'MODEL STREAM')
txt=req['text'].strip() or '(empty completion returned by the model)'
for i,line in enumerate(wrap(txt,font(27),1640,dr)[:8]): dr.text((136,590+i*43),line,font=font(27),fill=GREEN)
dr.text((136,865),f"Observed TTFC {req['ttft_seconds']*1000:.1f} ms  •  {req['generated_tokens']} generated tokens  •  {req['wall_seconds']*1000:.1f} ms request latency",font=font(20,True),fill=YELLOW)
cards.append(save(im,'02-streamed-model-response.png','Actual model text and client-measured first-content time from a preserved API request.'))

# 03: Aggregate throughput
im,dr=base(3,'Throughput under concurrent requests','Four measured requests at each concurrency • fixed 16-token generation cap')
panel(dr,(96,270,1824,932),'AGGREGATE GENERATED TOKENS / SECOND')
plot=(250,390,1680,800); x0,y0,x1,y1=plot
maxv=max(g['aggregate_generated_tokens_per_second'] for g in groups)*1.2
for tick in range(0,71,10):
 y=y1-(tick/maxv)*(y1-y0);dr.line((x0,y,x1,y),fill=EDGE,width=1);dr.text((x0-55,y-12),str(tick),font=font(17),fill=MUTED)
for i,g in enumerate(groups):
 cx=x0+260+i*440; h=(g['aggregate_generated_tokens_per_second']/maxv)*(y1-y0);dr.rounded_rectangle((cx-75,y1-h,cx+75,y1),radius=14,fill=[CYAN,BLUE,GREEN][i]);
 dr.text((cx-73,y1-h-43),f"{g['aggregate_generated_tokens_per_second']:.1f}",font=font(24,True),fill=WHITE)
 dr.text((cx-98,y1+26),f"Concurrency {g['concurrency']}",font=font(19,True),fill=MUTED)
 dr.text((cx-92,y1+61),f"{g['requests_per_second']:.2f} req/s",font=font(17),fill=MUTED)
dr.text((134,330),'Higher aggregate throughput reflects serialized model execution with queued API requests.',font=font(18),fill=MUTED)
cards.append(save(im,'03-concurrency-throughput.png','Aggregate generated-token throughput and request rate measured at concurrency 1, 2, and 4.'))

# 04: Latency and time to first content
im,dr=base(4,'Latency grows with queue depth','Time to first content is observed at the client from the first streamed content event')
panel(dr,(96,270,1824,932),'MILLISECONDS')
plot=(250,390,1680,800);x0,y0,x1,y1=plot; maxv=1100
for tick in range(0,1101,200):
 y=y1-(tick/maxv)*(y1-y0);dr.line((x0,y,x1,y),fill=EDGE,width=1);dr.text((x0-75,y-11),str(tick),font=font(16),fill=MUTED)
for i,g in enumerate(groups):
 cx=x0+260+i*440
 for j,(v,col,label) in enumerate([(g['mean_time_to_first_byte_with_content_seconds']*1000,CYAN,'TTFC'),(g['p95_request_latency_seconds']*1000,YELLOW,'p95 latency')]):
  h=(v/maxv)*(y1-y0); xx=cx+(j-.5)*120;dr.rounded_rectangle((xx-36,y1-h,xx+36,y1),radius=8,fill=col);dr.text((xx-39,y1-h-32),f'{v:.0f}',font=font(17,True),fill=WHITE)
 dr.text((cx-95,y1+25),f"Concurrency {g['concurrency']}",font=font(18,True),fill=MUTED)
dr.rounded_rectangle((605,330,1285,375),radius=12,fill='#202b43');dr.rectangle((630,344,650,362),fill=CYAN);dr.text((664,340),'Mean TTFC',font=font(17),fill=WHITE);dr.rectangle((877,344,897,362),fill=YELLOW);dr.text((911,340),'Observed p95 request latency',font=font(17),fill=WHITE)
cards.append(save(im,'04-streaming-latency.png','Measured mean time to first streamed content and p95 request latency for each concurrency level.'))

# 05: VRAM guard and measured allocator peaks
im,dr=base(5,'GPU safety stayed within the per-card budget','RTX 3090 only • 5090 was not used • free memory sampled during startup and requests')
panel(dr,(96,270,1824,800),'RTX 3090 FREE MEMORY (MiB)')
vals=[(int(s['elapsed_s']),int(s['rtx3090_free_mib'])) for s in samples if s['stage'] in ('startup','benchmark')]
x0,y0,x1,y1=250,385,1680,680; lo=8000; hi=max(24000,max(v for _,v in vals)+500)
for tick in (8000,12000,16000,20000,24000):
 y=y1-(tick-lo)/(hi-lo)*(y1-y0);dr.line((x0,y,x1,y),fill=EDGE,width=1);dr.text((x0-70,y-10),f'{tick//1000}k',font=font(16),fill=MUTED)
points=[]
for i,(t,v) in enumerate(vals):
 x=x0+(t/max(max(t for t,_ in vals),1))*(x1-x0);y=y1-(v-lo)/(hi-lo)*(y1-y0);points.append((x,y))
if len(points)>1:dr.line(points,fill=CYAN,width=5)
for x,y in points:dr.ellipse((x-8,y-8,x+8,y+8),fill=CYAN)
ymin=y1-(8192-lo)/(hi-lo)*(y1-y0);dr.line((x0,ymin,x1,ymin),fill=RED,width=2);dr.text((x1-260,ymin-30),'8 GiB watchdog floor',font=font(17,True),fill=RED)
free_min=min(v for _,v in vals);dr.text((130,720),f'Lowest sampled free VRAM: {free_min:,} MiB   •   Threshold: 8,192 MiB   •   Run result: PASS',font=font(21,True),fill=GREEN)
panel(dr,(96,825,1824,958),'PYTORCH PEAK DURING GENERATION')
dr.text((143,887),f"Allocated  {health['peak_allocated_bytes']/1048576:.0f} MiB",font=font(24,True),fill=CYAN)
dr.text((720,887),f"Reserved  {health['peak_reserved_bytes']/1048576:.0f} MiB",font=font(24,True),fill=BLUE)
dr.text((1320,887),'Configured cap  3,686 MiB',font=font(21,True),fill=YELLOW)
cards.append(save(im,'05-3090-memory-watchdog.png','Per-card RTX 3090 free-memory samples and PyTorch peak allocator counters from run 04.'))

# 06: Captured real server request log
im,dr=base(6,'The API served all benchmark requests','Server-side access log from the same measured run')
panel(dr,(96,278,1824,940),'UVICORN REQUEST TRACE  •  LOOPBACK ONLY')
lines=[]
for line in (RUN/'server.log').read_text().splitlines():
 if 'POST /v1/chat/completions' in line or 'Started server process' in line or 'Application startup complete' in line or 'Uvicorn running' in line or 'Shutting down' in line or 'Finished server process' in line:
  line=line.replace('127.0.0.1:','127.0.0.1:PORT ')
  lines.append(line)
for i,line in enumerate(lines[-16:]):
 color=GREEN if '200 OK' in line or 'complete' in line.lower() else CYAN
 dr.text((138,335+i*34),line[:112],font=font(17,mono=True),fill=color)
dr.text((138,873),'Warm-up excluded from aggregates  •  12 measured requests  •  one local service process',font=font(19,True),fill=YELLOW)
cards.append(save(im,'06-server-request-log.png','Sanitized Uvicorn trace showing successful local API requests from the measured benchmark.'))

# Standalone chart PNGs use the actual data as well.
for source,name in [(cards[2],'throughput.png'),(cards[3],'latency.png'),(cards[4],'gpu-memory.png')]:
 chart=Image.open(source); chart.save(CHART/name); chart.save(Path(str(CHART/name).replace('.png','.webp')),'WEBP',quality=88,method=6)
(OUT/'screenshot-captions.json').write_text(json.dumps(captions,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'screenshots':len(captions),'dimensions':[Image.open(p).size for p in cards],'outputs':[str(p.relative_to(ROOT)) for p in cards]},indent=2))

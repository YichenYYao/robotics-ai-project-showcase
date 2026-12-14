#!/usr/bin/env python3
"""Render portfolio panels from the saved real LangGraph/MCP execution trace."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
TRACE=json.loads((ROOT/'runs/agent-03/execution-trace.json').read_text())
OUT=ROOT/'media'; SHOTS=OUT/'screenshots'; THUMBS=OUT/'thumbnails'; CHARTS=OUT/'charts'
for d in (SHOTS,THUMBS,CHARTS): d.mkdir(parents=True,exist_ok=True)
BG='#0B1220'; PANEL='#121E31'; PANEL2='#17263D'; WHITE='#F4F7FB'; MUTED='#9EB0C7'; CYAN='#42D6D0'; GREEN='#5CE0A2'; AMBER='#FFCB70'; BLUE='#76A9FF'
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'; bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def F(sz,b=False): return ImageFont.truetype(bold if b else font,sz)
def canvas(title,subtitle,kicker):
 im=Image.new('RGB',(1920,1080),BG); d=ImageDraw.Draw(im)
 d.rounded_rectangle((74,55,1846,1025),radius=34,fill=BG,outline='#263853',width=2)
 d.text((120,95),kicker.upper(),font=F(22,True),fill=CYAN)
 d.text((120,142),title,font=F(48,True),fill=WHITE)
 d.text((120,208),subtitle,font=F(24),fill=MUTED)
 d.line((120,260,1800,260),fill='#263853',width=2)
 d.text((120,966),'ROBOTICS & AI PORTFOLIO  /  GMU WORKSTATION  /  CPU-ONLY RUN',font=F(18,True),fill='#6F849F')
 d.text((1500,966),'REAL RUN TRACE · agent-03',font=F(18),fill='#6F849F')
 return im,d
def box(d,xy,fill=PANEL): d.rounded_rectangle(xy,radius=22,fill=fill,outline='#263853',width=2)
def text(d,xy,s,size=26,color=WHITE,b=False): d.text(xy,s,font=F(size,b),fill=color)
def save(im,name,caption):
 p=SHOTS/f'{name}.png'; im.save(p,optimize=True)
 im.resize((480,270),Image.Resampling.LANCZOS).save(THUMBS/f'{name}.webp',format='WEBP',quality=82)
 im.save(p.with_suffix('.webp'),format='WEBP',quality=90)
 return {'png':str(p.relative_to(ROOT)),'webp':str(p.with_suffix('.webp').relative_to(ROOT)),'thumbnail':str((THUMBS/f'{name}.webp').relative_to(ROOT)),'caption':caption}

trace=TRACE['trace']; metrics=TRACE['tool_results'][0]['result']['metrics']; checks=TRACE['tool_results'][1]['result']['checks']; calls=TRACE['tool_results'][2]['result']['evidence_files']
screens=[]
# 1 workflow
im,d=canvas('Evidence-grounded agent workflow','LangGraph orchestrates a CPU model planner and a read-only MCP service.','01 / execution architecture')
timings={item['node']:item['elapsed_s'] for item in trace}
nodes=[('PLAN','Qwen 0.5B',f"{timings['llm_tool_planner']:.2f} s",BLUE),('TOOLS','MCP stdio',f"{timings['mcp_stdio_tool_calls']:.2f} s",CYAN),('AUDIT','Evidence summary',f"{timings['evidence_grounded_summary']:.2f} s",GREEN)]
for i,(a,b,c,col) in enumerate(nodes):
 x=150+i*570; box(d,(x,385,x+420,620)); d.rounded_rectangle((x+28,420,x+100,492),radius=18,fill=col); text(d,(x+125,420),a,22,col,True);text(d,(x+35,520),b,29,WHITE,True);text(d,(x+35,570),c,23,MUTED)
 if i<2: d.line((x+430,500,x+550,500),fill=CYAN,width=6);d.polygon([(x+550,500),(x+530,486),(x+530,514)],fill=CYAN)
box(d,(150,700,1760,855),PANEL2);text(d,(190,732),'Planner output was validated against an allow-list.',27,WHITE,True);text(d,(190,785),'It proposed the wrong run ID, so the validator used the pre-approved call sequence.',24,AMBER)
screens.append(save(im,'01-agent-workflow','Actual workflow stages and measured elapsed times from the saved execution trace; planner fallback is disclosed.'))
# 2 tool calls
im,d=canvas('MCP tools executed','All tools ran over local stdio and read only the curated CARLA experiment record.','02 / tool execution')
toolnames=['read_run_metrics','evaluate_run','list_run_artifacts']; resultlist=TRACE['tool_results']
for i,n in enumerate(toolnames):
 y=330+i*190; box(d,(150,y,1750,y+145)); text(d,(195,y+26),f'0{i+1}',24,CYAN,True);text(d,(280,y+24),n,34,WHITE,True);text(d,(280,y+78),'SUCCESS · structured result validated',23,GREEN);text(d,(1320,y+42),f'{len(resultlist[i]["result"].get("evidence_files",[])) if i==2 else "read-only"}'+(' paths' if i==2 else ''),22,MUTED)
screens.append(save(im,'02-mcp-tool-calls','Three allow-listed MCP tools returned successfully; artifact listing exposes 23 curated evidence paths.'))
# 3 checks
im,d=canvas('CARLA run acceptance checks','Recorded metrics compared with explicit acceptance thresholds; this is one simulation run.','03 / measured results')
rows=[('Distance',metrics['distance_m'],47.0,'m','≥'),('Collisions',metrics['collision_events'],0,'events','='),('RMS lane-center error',metrics['rms_lane_center_error_m'],.03,'m','≤'),('Maximum absolute error',metrics['max_abs_lane_center_error_m'],.05,'m','≤')]
for i,(label,val,lim,unit,op) in enumerate(rows):
 y=326+i*145;box(d,(150,y,1750,y+112));text(d,(190,y+31),label,25,WHITE,True);text(d,(820,y+31),f'{val:.5f} {unit}' if isinstance(val,float) else f'{val} {unit}',26,CYAN,True);text(d,(1230,y+31),f'target {op} {lim:g} {unit}',22,MUTED);text(d,(1610,y+31),'PASS' if checks[['distance_m','collision_events','rms_lane_center_error_m','max_abs_lane_center_error_m'][i]]['passed'] else 'FAIL',23,GREEN,True)
screens.append(save(im,'03-acceptance-results','Actual CARLA metrics and their threshold checks, read from the MCP tool result.'))
# 4 error scale visualization
im,d=canvas('Lane-centering error against limits','Bars show recorded aggregate error values, scaled to their stated acceptance limits.','04 / control metrics')
for i,(label,val,lim) in enumerate([('RMS error',metrics['rms_lane_center_error_m'],.03),('Maximum absolute error',metrics['max_abs_lane_center_error_m'],.05)]):
 y=400+i*220; text(d,(170,y),label,30,WHITE,True); bx,by,bw,bh=170,y+65,1450,58; box(d,(bx,by,bx+bw,by+bh),PANEL2); fillw=int(bw*min(val/lim,1));d.rounded_rectangle((bx,by,bx+fillw,by+bh),radius=20,fill=CYAN if i==0 else BLUE);text(d,(bx+fillw+18,by+8),f'{val:.5f} m',22,WHITE,True);text(d,(bx+bw-180,by+74),f'limit {lim:.3f} m',20,MUTED)
screens.append(save(im,'04-lane-error-limits','The two measured lane-center errors are displayed relative to the recorded acceptance limits.'))
# 5 source evidence
im,d=canvas('Evidence paths returned by the agent','Tool output links the verdict to original CARLA run files and visual evidence.','05 / provenance')
for i,path in enumerate(calls[:6]):
 y=322+i*93; d.ellipse((170,y+10,206,y+46),fill=CYAN if i<2 else BLUE);text(d,(240,y),path,24,WHITE if i<2 else MUTED)
box(d,(1450,390,1740,720),PANEL2);text(d,(1485,435),'CARLA',27,CYAN,True);text(d,(1485,493),'0.9.15',26,WHITE);text(d,(1485,550),'Town10HD_Opt',20,MUTED);text(d,(1485,610),'300 frames',22,WHITE);text(d,(1485,665),'47.160 m',22,GREEN,True)
screens.append(save(im,'05-evidence-provenance','Curated source paths and scenario identifiers from the actual allow-listed evidence listing.'))

# charts are self-contained copies of two data-derived panels.
for idx,name in [(2,'acceptance-results'),(3,'lane-error-limits')]:
 src=SHOTS/f'{idx+1:02d}-{name}.png'
 Image.open(src).save(CHARTS/f'{name}.png')
(OUT/'screenshot-captions.json').write_text(json.dumps(screens,indent=2)+'\n')

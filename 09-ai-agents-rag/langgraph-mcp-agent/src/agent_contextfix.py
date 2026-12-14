#!/usr/bin/env python3
"""Second-run LangGraph workflow testing Qwen native function-call formatting."""
from __future__ import annotations
import argparse, asyncio, json, os, re, sys, time
from pathlib import Path
from typing import Any, TypedDict
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4';os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from langgraph.graph import StateGraph, START, END
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT=Path(__file__).resolve().parents[1]
MODEL=os.environ.get('PORTFOLIO_MODEL_PATH',str(Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots'))
MODEL_ID='Qwen/Qwen2.5-0.5B-Instruct'
TASK=json.loads((ROOT/'configs/audit-task.json').read_text())
TOOLS=[
 {'name':'read_run_metrics','description':'Read actual recorded metrics for the allow-listed run. Call before reporting measured values.','parameters':{'type':'object','properties':{'run_id':{'type':'string'}},'required':['run_id']}},
 {'name':'list_run_artifacts','description':'List existing evidence paths for the allow-listed run; does not read arbitrary paths.','parameters':{'type':'object','properties':{'run_id':{'type':'string'}},'required':['run_id']}},
 {'name':'evaluate_run','description':'Compare recorded metrics against explicit thresholds.','parameters':{'type':'object','properties':{'run_id':{'type':'string'},'minimum_distance_m':{'type':'number'},'maximum_collision_events':{'type':'integer'},'maximum_rms_lane_center_error_m':{'type':'number'},'maximum_abs_lane_center_error_m':{'type':'number'}},'required':['run_id','minimum_distance_m','maximum_collision_events','maximum_rms_lane_center_error_m','maximum_abs_lane_center_error_m']}}
]

class State(TypedDict, total=False):
 task: str
 messages: list[dict[str,Any]]
 tool_calls: list[dict[str,Any]]
 tool_results: list[dict[str,Any]]
 trace: list[dict[str,Any]]
 final: str
 fallback_used: bool

class LocalQwen:
 def __init__(self,model_dir:Path):
  self.tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
  self.model=AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,torch_dtype=torch.float32,device_map='cpu')
  self.model.eval();torch.set_num_threads(4)
 def generate(self,messages,max_tokens=512,tools=None):
  prompt=self.tok.apply_chat_template(messages,tools=tools,tokenize=False,add_generation_prompt=True)
  inputs=self.tok(prompt,return_tensors='pt')
  with torch.inference_mode():out=self.model.generate(**inputs,max_new_tokens=max_tokens,do_sample=False,pad_token_id=self.tok.eos_token_id)
  return self.tok.decode(out[0][inputs['input_ids'].shape[1]:],skip_special_tokens=True).strip()

def parse_json(text):
 text=text.strip()
 text=re.sub(r'^```(?:json)?\s*|\s*```$','',text,flags=re.I)
 try:return json.loads(text)
 except Exception:
  m=re.search(r'\{.*\}',text,re.S)
  if m:return json.loads(m.group(0))
  raise

def validated_calls(raw):
 allow={x['name'] for x in TOOLS};calls=[]
 for c in raw:
  name=c.get('name') or c.get('function',{}).get('name')
  args=c.get('arguments') or c.get('function',{}).get('arguments') or {}
  if isinstance(args,str):args=json.loads(args)
  if name not in allow or not isinstance(args,dict):continue
  if args.get('run_id')!=TASK['run_id']:continue
  calls.append({'name':name,'arguments':args})
 # Every requested fact is fetched and checked before the final answer.
 names={c['name'] for c in calls}
 if not {'read_run_metrics','evaluate_run','list_run_artifacts'}<=names: return None
 return calls

def native_tool_calls(raw):
 """Parse Qwen's chat-template <tool_call> blocks; reject malformed JSON."""
 calls=[]
 for block in re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>',raw,re.S):
  item=parse_json(block)
  if isinstance(item,dict) and 'name' in item:
   calls.append({'name':item['name'],'arguments':item.get('arguments',{})})
 return calls

def fallback_calls():
 t=TASK['thresholds'];rid=TASK['run_id']
 return [
  {'name':'read_run_metrics','arguments':{'run_id':rid}},
  {'name':'evaluate_run','arguments':{'run_id':rid,'minimum_distance_m':t['minimum_distance_m'],'maximum_collision_events':t['maximum_collision_events'],'maximum_rms_lane_center_error_m':t['maximum_rms_lane_center_error_m'],'maximum_abs_lane_center_error_m':t['maximum_abs_lane_center_error_m']}},
  {'name':'list_run_artifacts','arguments':{'run_id':rid}}]

def make_graph(llm,server_python):
 async def plan(state:State):
  started=time.time();system=('Audit the provided CARLA run using the available functions. The exact opaque run_id is '+TASK['run_id']+'. Copy it character-for-character. Call read_run_metrics first, evaluate_run with the exact thresholds, then list_run_artifacts. Do not replace the run_id with a placeholder. Do not invent values or file paths. After tool results, the workflow will write the verdict.')
  user_task=state['task']+'\nExact target run_id: '+TASK['run_id']+'\nExact thresholds: '+json.dumps(TASK['thresholds'],sort_keys=True)+'\nCall these functions in order: read_run_metrics, evaluate_run, list_run_artifacts.'
  msg=[{'role':'system','content':system}, {'role':'user','content':user_task}]
  hf_tools=[{'type':'function','function':{'name':t['name'],'description':t['description'],'parameters':t['parameters']}} for t in TOOLS]
  raw=llm.generate(msg,512,hf_tools)
  try:calls=validated_calls(native_tool_calls(raw));fallback=calls is None
  except Exception:calls=None;fallback=True
  if fallback:calls=fallback_calls()
  return {'messages':msg+[{'role':'assistant','content':raw}],'tool_calls':calls,'fallback_used':fallback,'trace':[{'node':'llm_tool_planner','raw_output':raw,'accepted_tool_calls':calls,'fallback_used':fallback,'elapsed_s':round(time.time()-started,3)}]}
 async def invoke(state:State):
  started=time.time();params=StdioServerParameters(command=server_python,args=[str(ROOT/'src/mcp_server.py')],env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
  results=[]
  async with stdio_client(params) as (read,write):
   async with ClientSession(read,write) as session:
    init=await session.initialize();available=await session.list_tools();valid={t.name for t in available.tools}
    for call in state['tool_calls']:
     if call['name'] not in valid:results.append({'tool':call['name'],'error':'not exposed by MCP server'});continue
     res=await session.call_tool(call['name'],call['arguments'])
     text='\n'.join(getattr(c,'text','') for c in res.content if getattr(c,'text',None))
     try:payload=json.loads(text)
     except Exception:payload={'text':text}
     results.append({'tool':call['name'],'arguments':call['arguments'],'result':payload,'is_error':bool(getattr(res,'is_error',False))})
  return {'tool_results':results,'trace':state.get('trace',[])+[{'node':'mcp_stdio_tool_calls','server':'local read-only MCP stdio','tools':[r['tool'] for r in results],'elapsed_s':round(time.time()-started,3)}]}
 async def answer(state:State):
  started=time.time()
  by_name={x['tool']:x['result'] for x in state['tool_results']}
  record=by_name['read_run_metrics'];m=record['metrics'];checks=by_name['evaluate_run']['checks'];files=by_name['list_run_artifacts']['evidence_files']
  passed=lambda name: 'PASS' if checks[name]['passed'] else 'FAIL'
  final=(f"Simulated CARLA run {record['run_id']}: distance {m['distance_m']:.3f} m ({passed('distance_m')}); "
         f"collisions {m['collision_events']} ({passed('collision_events')}); RMS lane-center error "
         f"{m['rms_lane_center_error_m']:.5f} m ({passed('rms_lane_center_error_m')}); maximum absolute error "
         f"{m['max_abs_lane_center_error_m']:.5f} m ({passed('max_abs_lane_center_error_m')}). "
         f"Evidence: {files[1]}; {files[2]}.")
  trace=state.get('trace',[])+[{'node':'evidence_grounded_summary','mode':'deterministic rendering from validated MCP results','elapsed_s':round(time.time()-started,3)}]
  return {'final':final,'trace':trace,'messages':state.get('messages',[])+[{'role':'assistant','content':final}]}
 def route(state:State):return 'mcp_tools' if state.get('tool_calls') else 'answer'
 g=StateGraph(State);g.add_node('plan_tools',plan);g.add_node('mcp_tools',invoke);g.add_node('summarize',answer)
 g.add_edge(START,'plan_tools');g.add_conditional_edges('plan_tools',route,{'mcp_tools':'mcp_tools','answer':'summarize'});g.add_edge('mcp_tools','summarize');g.add_edge('summarize',END)
 return g.compile()

async def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--model-dir',type=Path,default=Path(MODEL));a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 if not torch.cuda.is_available() or torch.cuda.device_count()==0: gpu=False
 else: raise RuntimeError('GPU visible despite CPU-only policy')
 llm=LocalQwen(a.model_dir);graph=make_graph(llm,sys.executable);started=time.time();result=await graph.ainvoke({'task':TASK['task']});elapsed=time.time()-started
 artifacts={'actual_langgraph_run':True,'execution_device':'CPU only; CUDA_VISIBLE_DEVICES empty','gpu_used':gpu,'model_id':MODEL_ID,'model_revision':os.environ.get('PORTFOLIO_MODEL_REVISION','unknown'),'task':TASK,'tool_count':len(TOOLS),'tool_names':[t['name'] for t in TOOLS],'tool_calls':result['tool_calls'],'tool_results':result['tool_results'],'fallback_used':result['fallback_used'],'final_answer':result['final'],'trace':result['trace'],'elapsed_s':elapsed,'langgraph_nodes':['plan_tools','mcp_tools','summarize'],'mcp_transport':'stdio','source_case':'04-carla/lane-tracking/metrics.json'}
 artifacts['plannerInterface']='Qwen native chat-template function calling via Transformers tools schema'
 (a.out/'execution-trace.json').write_text(json.dumps(artifacts,indent=2)+'\n');(a.out/'agent-output.md').write_text('# Agent audit output\n\n'+result['final']+'\n')
 (a.out/'tool-schemas.json').write_text(json.dumps(TOOLS,indent=2)+'\n');print(json.dumps({'elapsed_s':elapsed,'gpu_used':gpu,'fallback_used':result['fallback_used'],'tools':[x['tool'] for x in result['tool_results']],'final_answer':result['final']},indent=2))
 if len(result['tool_results'])<3 or any(x.get('is_error') for x in result['tool_results']):raise SystemExit('Tool call workflow incomplete')
if __name__=='__main__':asyncio.run(main())

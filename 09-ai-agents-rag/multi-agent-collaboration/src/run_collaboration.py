#!/usr/bin/env python3
"""Run three CPU-only Qwen role agents in a LangGraph evidence-review workflow."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, sys, time
from importlib.metadata import version
from pathlib import Path
from typing import TypedDict, Any

ROOT=Path(__file__).resolve().parents[1]
CONFIG=json.loads((ROOT/'configs/task.json').read_text())
EVIDENCE_PATH=ROOT/CONFIG['input_evidence']
RUNS=ROOT/'results'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from langgraph.graph import StateGraph, END

THREADS=min(4,os.cpu_count() or 1)
torch.set_num_threads(THREADS)
if torch.cuda.is_available():
    raise RuntimeError('GPU is visible; refusing to run this CPU-only workflow with CUDA enabled.')

MODEL_ID=CONFIG['model']; REVISION=CONFIG['model_revision']
tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(MODEL_ID,revision=REVISION,local_files_only=True,dtype=torch.float32)
model.to('cpu'); model.eval()
model.generation_config.do_sample=False
model.generation_config.temperature=None
model.generation_config.top_p=None
model.generation_config.top_k=None

class State(TypedDict, total=False):
    evidence: dict[str,Any]
    researcher: str
    engineer: str
    reviewer: str
    reviewer_raw: str
    tool_calls: list[dict[str,Any]]
    trace: list[dict[str,Any]]
    validation: dict[str,Any]
    started: float

def model_reply(role: str, instruction: str, context: str) -> tuple[str,float]:
    messages=[
        {'role':'system','content':f'You are the {role} in a robotics research review. Use only the supplied evidence. Be concise, state uncertainty, and do not invent measurements.'},
        {'role':'user','content':instruction+'\n\nEvidence/context:\n'+context}
    ]
    inputs=tokenizer.apply_chat_template(messages,add_generation_prompt=True,return_tensors='pt')
    attention_mask=torch.ones_like(inputs,dtype=torch.long)
    started=time.time()
    with torch.inference_mode():
        output=model.generate(inputs.to('cpu'),attention_mask=attention_mask.to('cpu'),max_new_tokens=CONFIG['max_new_tokens_per_role'],do_sample=False,pad_token_id=tokenizer.eos_token_id,eos_token_id=tokenizer.eos_token_id)
    seconds=time.time()-started
    answer=tokenizer.decode(output[0][inputs.shape[1]:],skip_special_tokens=True).strip()
    return answer,seconds

def tool_read_evidence() -> dict[str,Any]:
    data=json.loads(EVIDENCE_PATH.read_text())
    if data.get('episodeCount')!=sum(x['episodes'] for x in data['evaluations']):
        raise ValueError('Episode totals do not match the seed table')
    return data

def tool_compute_seed_summary(data: dict[str,Any]) -> dict[str,Any]:
    n=sum(x['episodes'] for x in data['evaluations'])
    succ=sum(x['successes'] for x in data['evaluations'])
    mean_sum=sum(x['meanSumReward']*x['episodes'] for x in data['evaluations'])/n
    mean_max=sum(x['meanMaxReward']*x['episodes'] for x in data['evaluations'])/n
    return {'episodes':n,'successes':succ,'success_rate_percent':100*succ/n,'weighted_mean_sum_reward':mean_sum,'weighted_mean_max_reward':mean_max,'seed_successes':{str(x['seed']):x['successes'] for x in data['evaluations']}}

def tool_validate_metrics(data: dict[str,Any], summary: dict[str,Any]) -> dict[str,Any]:
    checks={
        'seed_episode_totals_match':summary['episodes']==data['episodeCount'],
        'seed_success_totals_match':summary['successes']==data['aggregateSuccesses'],
        'success_rate_matches':abs(summary['success_rate_percent']-data['aggregateSuccessRatePercent'])<1e-9,
        'mean_sum_reward_matches':abs(summary['weighted_mean_sum_reward']-data['aggregateMeanSumReward'])<1e-9,
        'mean_max_reward_matches':abs(summary['weighted_mean_max_reward']-data['aggregateMeanMaxReward'])<1e-9,
        'all_five_seeds_present':len(data['evaluations'])==data['seedCount']==5,
    }
    return {'checks':checks,'passed':all(checks.values()),'policy_decision':'Keep In Progress; observed success is too sparse to claim reliable task completion.' if all(checks.values()) and summary['success_rate_percent']<50 else 'Human review required.'}

def tool_validate_role_text(researcher_message: str, engineer_message: str, reviewer_message: str) -> dict[str,Any]:
    r=researcher_message.lower(); e=engineer_message.lower(); v=reviewer_message.lower()
    has_episode_rate=('2.5' in r and ('40' in r or 'forty' in r) and ('1' in r or 'one' in r))
    engineer_is_proposal=any(w in e for w in ('diagnostic','test','evaluate','measure','ablation'))
    reviewer_repeats_ground_truth=('2.5' in v and '40' in v and 'in progress' in v and any(w in v for w in ('sparse','reliable','cannot')))
    no_reward_conflation=not ('41.44 matches 34.96' in v or '41.44 is 34.96' in v)
    checks={'researcher_states_pooled_episode_rate':has_episode_rate,'engineer_proposes_a_future_test':engineer_is_proposal,'reviewer_repeats_status_and_success_rate':reviewer_repeats_ground_truth,'reviewer_does_not_equate_pooled_and_seed_reward':no_reward_conflation}
    return {'checks':checks,'passed':all(checks.values()),'note':'Rule-based checks inspect required evidence phrases and a known pooled-versus-seed reward conflation; they do not prove general language correctness.'}

def researcher(state: State) -> dict[str,Any]:
    t=time.time(); data=tool_read_evidence(); tool={'name':'read_versioned_evaluation_evidence','output':{'checkpointStep':data['checkpointStep'],'episodes':data['episodeCount'],'seeds':[x['seed'] for x in data['evaluations']]}}
    context=json.dumps({'checkpointStep':data['checkpointStep'],'pooled_over_all_40_episodes':{'successes':data['aggregateSuccesses'],'episodes':data['episodeCount'],'success_rate_percent':data['aggregateSuccessRatePercent'],'weighted_mean_sum_reward':data['aggregateMeanSumReward'],'weighted_mean_max_reward':data['aggregateMeanMaxReward']},'seed_1000_only':{'episodes':8,'successes':1,'mean_sum_reward':34.960952386203154},'perSeed':[{'seed':x['seed'],'episodes':x['episodes'],'successes':x['successes'],'meanSumReward':x['meanSumReward']} for x in data['evaluations']]})
    msg,seconds=model_reply('Researcher','State the pooled result exactly as one of 40 episodes (2.5%) succeeded. Distinguish the pooled mean sum reward 41.441 from seed 1000 mean sum reward 34.961. Do not call a 2.5% success rate reliable. Use at most 75 words.',context)
    event={'role':'Researcher','model':MODEL_ID,'message':msg,'tool':tool,'generation_seconds':seconds,'elapsed_seconds':time.time()-t}
    return {'evidence':data,'researcher':msg,'tool_calls':state.get('tool_calls',[])+[tool],'trace':state.get('trace',[])+[event]}

def engineer(state: State) -> dict[str,Any]:
    t=time.time(); data=state['evidence']; summary=tool_compute_seed_summary(data)
    tool={'name':'compute_weighted_seed_summary','output':summary}
    context=json.dumps({'deterministic_summary':summary,'researcher_note':state['researcher'],'known_limitation':'Only 1/40 episodes succeeded; suggestions are future diagnostics, not measured improvements.'})
    msg,seconds=model_reply('Robotics Engineer','Propose exactly two future diagnostic tests for this ACT behavior-cloning policy. Label both as untested proposals. Do not claim an improvement was measured. Keep under 75 words.',context)
    event={'role':'Robotics Engineer','model':MODEL_ID,'message':msg,'tool':tool,'generation_seconds':seconds,'elapsed_seconds':time.time()-t}
    return {'engineer':msg,'tool_calls':state.get('tool_calls',[])+[tool],'trace':state.get('trace',[])+[event]}

def reviewer(state: State) -> dict[str,Any]:
    t=time.time(); check=tool_validate_metrics(state['evidence'],tool_compute_seed_summary(state['evidence']))
    tool={'name':'validate_numeric_claims_and_status','output':check}
    context=json.dumps({'numeric_checks':check['checks'],'all_numeric_checks_passed':check['passed'],'ground_truth':'Pooled result: 1 of 40 episodes (2.5%) succeeded. Pooled mean sum reward: 41.441. Seed 1000 mean sum reward: 34.961. Status decision: Keep In Progress because success is sparse.','researcher':state['researcher'],'engineer':state['engineer']})
    msg,seconds=model_reply('Reviewer','Review the two role messages for a pooled-versus-seed confusion. Return one concise sentence that states exactly: 1 of 40 (2.5%) succeeded, the policy stays In Progress, and this does not establish reliability. Do not compare reward means.',context)
    text_result=tool_validate_role_text(state['researcher'],state['engineer'],msg)
    text_tool={'name':'validate_role_text_grounding','output':text_result}
    fallback=not text_result['passed']
    final_message=msg
    tools=[tool,text_tool]
    fallback_tool=None
    if fallback:
        final_message='Rule-based reviewer fallback: '+check['policy_decision']+' The pooled result is 1 of 40 episodes (2.5%); this is insufficient evidence of reliable task completion.'
        fallback_tool={'name':'render_canonical_review_fallback','output':{'message':final_message,'basis':'deterministic metric checks only','model_text_used_as_authority':False}}
        tools.append(fallback_tool)
    combined={**check,'metricsChecksPassed':check['passed'],'roleText':text_result,'fallbackApplied':fallback,'passed':check['passed'] and (text_result['passed'] or fallback)}
    event={'role':'Reviewer','model':MODEL_ID,'message':msg,'final_message':final_message,'tool':tool,'text_gate_tool':text_tool,'fallback_tool':fallback_tool,'fallback_applied':fallback,'generation_seconds':seconds,'elapsed_seconds':time.time()-t}
    return {'reviewer':final_message,'reviewer_raw':msg,'validation':combined,'tool_calls':state.get('tool_calls',[])+tools,'trace':state.get('trace',[])+[event]}

def create_graph():
    graph=StateGraph(State)
    graph.add_node('researcher',researcher); graph.add_node('robotics_engineer',engineer); graph.add_node('reviewer',reviewer)
    graph.set_entry_point('researcher'); graph.add_edge('researcher','robotics_engineer'); graph.add_edge('robotics_engineer','reviewer'); graph.add_edge('reviewer',END)
    return graph.compile()

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run-id',default='agent-collaboration-run-01'); args=parser.parse_args()
    out=RUNS/args.run_id
    if out.exists(): raise FileExistsError(f'Refusing to overwrite existing run {out}')
    out.mkdir(parents=True)
    started=time.time(); result=create_graph().invoke({'tool_calls':[],'trace':[]})
    data=result['evidence']; summary=tool_compute_seed_summary(data); validation=result['validation']
    artifact={'task':CONFIG['task'],'workflow':'Researcher → Robotics Engineer → Reviewer with deterministic text gate and explicit fallback','tool_calls':result['tool_calls'],'trace':result['trace'],'deterministic_summary':summary,'validation':validation,'reviewerRawMessage':result['reviewer_raw'],'finalReviewerMessage':result['reviewer'],'source_evidence_sha256':data['sourceSha256'],'execution':{'model':MODEL_ID,'model_revision':REVISION,'device':'CPU','cuda_visible':False,'torch':torch.__version__,'transformers':__import__('transformers').__version__,'langgraph':version('langgraph'),'python':sys.version.split()[0],'platform':platform.platform(),'cpu_threads':THREADS,'wall_seconds':time.time()-started}}
    (out/'workflow.json').write_text(json.dumps(artifact,indent=2,ensure_ascii=False)+'\n')
    report=(f"# Evidence Review: ACT PushT 100k Checkpoint\n\n## Researcher\n{result['researcher']}\n\n## Robotics Engineer\n{result['engineer']}\n\n## LLM Reviewer output (raw)\n{result['reviewer_raw']}\n\n## Final review\n{result['reviewer']}\n\n## Deterministic validation\n\n- Held-out episodes: {summary['episodes']}\n- Successes: {summary['successes']} ({summary['success_rate_percent']:.2f}%)\n- Mean sum reward: {summary['weighted_mean_sum_reward']:.3f}\n- Mean maximum normalized reward: {summary['weighted_mean_max_reward']:.3f}\n- Seed successes: {json.dumps(summary['seed_successes'])}\n- Numeric checks passed: {validation['metricsChecksPassed']}\n- LLM text gate passed: {validation['roleText']['passed']}\n- Rule-based fallback applied: {validation['fallbackApplied']}\n- Overall workflow validation passed: {validation['passed']}\n- Decision: {validation['policy_decision']}\n\nThe raw model reviewer output is retained. If it fails this task-specific text gate, the final report uses a clearly labeled rule-based fallback from validated metrics. This guard is not a general language fact-checker. No proposed change was trained or evaluated in this run.\n")
    (out/'final-review.md').write_text(report)
    metrics={'projectId':'multi-agent-collaboration','model':MODEL_ID,'modelRevision':REVISION,'modelSizeParameters':500000000,'device':'CPU','cudaVisible':False,'workflowRoles':['Researcher','Robotics Engineer','Reviewer'],'toolCallCount':len(result['tool_calls']),'heldOutEpisodes':summary['episodes'],'successes':summary['successes'],'successRatePercent':summary['success_rate_percent'],'meanSumReward':summary['weighted_mean_sum_reward'],'meanMaximumReward':summary['weighted_mean_max_reward'],'numericValidationPassed':validation['metricsChecksPassed'],'roleTextGatePassed':validation['roleText']['passed'],'safeFallbackApplied':validation['fallbackApplied'],'workflowValidationPassed':validation['passed'],'policyDecision':validation['policy_decision'],'wallSeconds':artifact['execution']['wall_seconds'],'execution':artifact['execution']}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'run':str(out),'agents':len(result['trace']),'toolCalls':len(result['tool_calls']),'validationPassed':validation['passed'],'decision':validation['policy_decision'],'wallSeconds':round(artifact['execution']['wall_seconds'],2),'meanSumReward':summary['weighted_mean_sum_reward'],'successRatePercent':summary['success_rate_percent']},indent=2))
if __name__=='__main__': main()

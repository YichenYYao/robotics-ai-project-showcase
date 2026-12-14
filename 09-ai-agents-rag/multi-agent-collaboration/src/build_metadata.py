#!/usr/bin/env python3
"""Build website metadata and a checksummed manifest for this project."""
from __future__ import annotations
import argparse, hashlib, json, shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]; WEB=ROOT/'web-assets'
M=json.loads((ROOT/'metrics.json').read_text()); ENV=json.loads((ROOT/'environment.json').read_text())
captions=[
 ('01-agent-workflow','Executed three-role LangGraph sequence and the bounded Python tools.'),
 ('02-heldout-evidence','Observed ACT success counts by seed from five actual eight-episode evaluations.'),
 ('03-agent-messages','Verbatim Qwen role messages, including the reviewer text error.'),
 ('04-validator-results','Six numeric checks passed; the LLM text gate failed and the explicit rule fallback applied.'),
 ('05-runtime-provenance','Cached model revision and CPU-only software/runtime details from the workstation run.')]
screens=[{'png':f'media/screenshots/{n}.png','webp':f'media/screenshots/{n}.webp','thumbnail':f'media/thumbnails/{n}.webp','caption':c} for n,c in captions]
project={
 'id':'multi-agent-collaboration','category':'09-ai-agents-rag','title':'Multi-Agent Collaboration for Robotics Evidence Review',
 'subtitle':'CPU-only Researcher → Robotics Engineer → Reviewer with deterministic fallback',
 'shortDescription':'Three Qwen role agents review a 40-episode ACT evaluation; a Python gate catches bad reviewer text and preserves a grounded decision.',
 'description':'A LangGraph pipeline uses one cached Qwen2.5-0.5B-Instruct checkpoint with three role prompts to examine a real ACT PushT evaluation. Numeric evidence is checked in Python. The small-model reviewer failed its text-grounding gate, so a labeled rule-based fallback produced the final status while preserving the raw model response.',
 'technicalObjectives':['Pass a fixed evidence task through three role prompts with traceable messages.','Use bounded local tools to compute and verify key evaluation metrics.','Detect reviewer text that confuses pooled and per-seed evidence and fall back visibly.'],
 'techStack':['Python 3.12.16','PyTorch 2.15.0+cpu','Transformers 4.57.6','LangGraph 1.2.25','Qwen2.5-0.5B-Instruct'],
 'implementation':'A three-node LangGraph workflow reads fixed JSON evidence, computes weighted metrics, invokes three advisory role prompts, validates numeric totals and role text, and applies an explicit rule-based review fallback when the LLM text gate fails.',
 'experimentalSetup':ENV,
 'results':f"Across {M['heldOutEpisodes']} ACT evaluation episodes, {M['successes']} succeeded ({M['successRatePercent']:.1f}%). Six numeric checks passed. The LLM reviewer text gate failed in the canonical run and the labeled fallback passed the overall gate, retaining the correct In Progress recommendation.",
 'metrics':{'roleCount':3,'toolCallCount':M['toolCallCount'],'heldOutEpisodes':M['heldOutEpisodes'],'successes':M['successes'],'successRatePercent':M['successRatePercent'],'meanSumReward':M['meanSumReward'],'meanMaximumReward':M['meanMaximumReward'],'numericValidationPassed':M['numericValidationPassed'],'roleTextGatePassed':M['roleTextGatePassed'],'safeFallbackApplied':M['safeFallbackApplied'],'workflowValidationPassed':M['workflowValidationPassed'],'canonicalRunId':M['canonicalRunId'],'wallSeconds':M['wallSeconds']},
 'coverImage':'media/cover.webp','demoVideo':'media/demo.mp4','screenshots':screens,'screenshotCaptions':[x['caption'] for x in screens],
 'charts':['media/charts/success-by-seed.png'],'sourceCodePath':'src/','documentationPath':'README.md','reproductionPath':'reproduction.md','technicalNotesPath':'technical-notes.md','status':'Completed',
 'executionMode':['Custom Implementation','Pretrained Model Inference'],
 'attribution':'Qwen2.5-0.5B-Instruct is pretrained; the workflow was authored for this fixed review task. No model weights are included.',
 'originalRepository':'https://github.com/langchain-ai/langgraph',
 'license':'Project code and generated analysis: MIT; Qwen model: Apache-2.0; LangGraph: MIT.',
 'environment':ENV,
 'limitations':['All three LLM roles share one 0.5B model; prompts do not create independent models.','The reviewer failed text grounding and required a deterministic fallback.','Text gate is task-specific, not a general fact checker.','One fixed evidence-review task does not establish general agent reliability.','Video is a 15-second H.264 evidence montage, not a live agent or simulator recording.']
}
(ROOT/'project.json').write_text(json.dumps(project,indent=2,ensure_ascii=False)+'\n')
parser=argparse.ArgumentParser();parser.add_argument('--refresh',action='store_true');args=parser.parse_args()
if WEB.exists() and any(WEB.iterdir()) and not args.refresh: raise SystemExit(f'Refusing to overwrite non-empty web-assets without --refresh: {WEB}')
WEB.mkdir(parents=True,exist_ok=True)
for f in sorted(ROOT.rglob('*')):
 if not f.is_file() or WEB in f.parents or f.name=='asset-manifest.json':continue
 rel=f.relative_to(ROOT)
 if any(x in {'__pycache__','.venv','.local-only'} for x in rel.parts) or f.suffix=='.pyc':continue
 dest=WEB/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
for name in ('project.json','README.md','technical-notes.md','reproduction.md','sources.md','requirements.txt','environment.json'):
 src=ROOT/name
 if src.is_file():
  dest=WEB/'metadata'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
files=[]
for f in sorted(x for x in WEB.rglob('*') if x.is_file() and x.name!='asset-manifest.json'):
 rel=f.relative_to(WEB).as_posix();ext=f.suffix.lower().lstrip('.') or 'file'
 if rel.startswith('media/screenshots/'):purpose='Visualization from actual role messages or measured source evidence'
 elif rel.startswith('media/charts/'):purpose='Chart computed from source ACT evaluation metrics'
 elif rel=='media/demo.mp4':purpose='15-second H.264 montage of evidence cards; not a live session'
 elif rel.startswith('results/'):purpose='Actual LLM role messages, tool outputs, validation and run metrics'
 elif rel.startswith('data/'):purpose='Sanitized evidence copied from the ACT 100k evaluation'
 else:purpose='Project code, configuration, source, metrics or documentation'
 files.append({'path':rel,'type':ext,'purpose':purpose,'size_bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'coordinate_frame':None,'units':None,'sampling_rate_hz':None,'joint_names':[],'joint_order':[],'rotation_representation':None,'source':'See sources.md; the numeric evidence is hashed in data/evidence.json','license':'See sources.md','execution_mode':'Custom Implementation; Pretrained Model Inference; CPU-only','verified':True})
manifest={'projectName':project['title'],'projectId':project['id'],'category':project['category'],'status':project['status'],'executionMode':project['executionMode'],'source':'See sources.md','license':project['license'],'verified':True,'coordinateFrame':None,'units':'Rewards and evaluation counts as recorded by source evaluator','samplingRateHz':None,'jointNames':[],'jointOrder':[],'rotationRepresentation':None,'knownLimitations':project['limitations'],'files':files}
(WEB/'asset-manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'project':str(ROOT/'project.json'),'manifestFiles':len(files)},indent=2))

#!/usr/bin/env python3
"""Small, verifiable GRPO + LoRA experiment using TRL and a cached Qwen model."""
import json, os, random, re, time
from pathlib import Path
import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer

ROOT=Path(__file__).resolve().parents[1]
MODEL='Qwen/Qwen2.5-0.5B-Instruct'
SEED=42
TRAIN=[
 ('18 + 27',45),('64 - 29',35),('13 * 7',91),('96 / 8',12),
 ('125 + 38',163),('203 - 87',116),('14 * 12',168),('225 / 15',15),
 ('37 + 58',95),('144 - 69',75),('16 * 9',144),('168 / 12',14),
 ('218 + 47',265),('301 - 146',155),('17 * 11',187),('252 / 18',14),
]
HELDOUT=[('29 + 46',75),('175 - 68',107),('19 * 8',152),('196 / 14',14),('247 + 86',333),('400 - 173',227),('23 * 9',207),('288 / 16',18)]

def prompt_for(expression,tokenizer):
    messages=[{'role':'user','content':f"Solve this integer arithmetic problem: {expression}. Give brief working and finish with exactly one tag like <answer>42</answer>."}]
    return tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)

def extract_text(item):
    if isinstance(item,str): return item
    if isinstance(item,list):
        for message in reversed(item):
            if isinstance(message,dict) and message.get('role')=='assistant': return str(message.get('content',''))
        if item and isinstance(item[-1],dict): return str(item[-1].get('content',''))
    if isinstance(item,dict): return str(item.get('content',''))
    return str(item)

def exact_reward(completions, answer, **kwargs):
    scores=[]
    for completion,gold in zip(completions,answer):
        text=extract_text(completion)
        match=re.search(r'<answer>\s*(-?\d+)\s*</answer>',text,re.I)
        scores.append(1.0 if match and int(match.group(1))==int(gold) else 0.0)
    return scores

def format_reward(completions, **kwargs):
    return [0.1 if re.search(r'<answer>\s*-?\d+\s*</answer>',extract_text(c),re.I) else 0.0 for c in completions]

def evaluate(model,tokenizer,pairs,device):
    rows=[]; correct=0; model.eval()
    for expr,gold in pairs:
        prompt=prompt_for(expr,tokenizer)
        inputs=tokenizer(prompt,return_tensors='pt').to(device)
        with torch.inference_mode():
            output=model.generate(**inputs,max_new_tokens=64,do_sample=False,pad_token_id=tokenizer.eos_token_id)
        text=tokenizer.decode(output[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
        match=re.search(r'<answer>\s*(-?\d+)\s*</answer>',text,re.I)
        parsed=int(match.group(1)) if match else None
        ok=parsed==gold; correct+=int(ok)
        rows.append({'expression':expr,'expected':gold,'parsed':parsed,'exact_match':ok,'completion':text})
    return {'correct':correct,'total':len(pairs),'accuracy':correct/len(pairs),'samples':rows}

def main():
    set_seed(SEED); random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    run=Path(os.environ.get('GRPO_RUN_DIR',str(ROOT/'runs/grpo-qwen05b-01'))); run.mkdir(parents=True,exist_ok=True)
    (ROOT/'logs').mkdir(exist_ok=True)
    device='cuda:0'; torch.backends.cuda.matmul.allow_tf32=True
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=True)
    tokenizer.padding_side='left'
    if tokenizer.pad_token is None: tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,trust_remote_code=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to(device)
    base_eval=evaluate(model,tokenizer,HELDOUT,device)
    dataset=Dataset.from_list([{'prompt':prompt_for(expr,tokenizer),'answer':str(ans)} for expr,ans in TRAIN])
    peft=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,bias='none',task_type='CAUSAL_LM',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])
    args=GRPOConfig(output_dir=str(run/'trainer-output'),learning_rate=1.0e-5,num_train_epochs=3,
        per_device_train_batch_size=4,gradient_accumulation_steps=1,num_generations=2,
        max_prompt_length=128,max_completion_length=64,temperature=0.9,top_p=0.95,beta=0.04,
        bf16=True,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
        logging_strategy='steps',logging_steps=1,save_strategy='no',report_to='none',
        remove_unused_columns=False,seed=SEED,data_seed=SEED,use_vllm=False,disable_tqdm=True)
    trainer=GRPOTrainer(model=model,reward_funcs=[exact_reward,format_reward],args=args,
        train_dataset=dataset,processing_class=tokenizer,peft_config=peft)
    t0=time.perf_counter(); trainer.train(); train_s=time.perf_counter()-t0
    adapter=run/'adapter'; trainer.save_model(str(adapter)); tokenizer.save_pretrained(adapter)
    post=evaluate(trainer.model,tokenizer,HELDOUT,device)
    logs=trainer.state.log_history
    result={'algorithm':'Group Relative Policy Optimization (GRPO)','model':MODEL,'model_mode':'pretrained instruction model; LoRA adapter fine-tuning','execution_device':torch.cuda.get_device_name(0),'seed':SEED,'train_examples':len(TRAIN),'heldout_examples':len(HELDOUT),'num_generations':2,'optimizer_steps':trainer.state.global_step,'training_seconds':train_s,'baseline_eval':base_eval,'post_grpo_eval':post,'accuracy_delta':post['accuracy']-base_eval['accuracy'],'log_history':logs,'gpu_peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,'limitations':['Small synthetic arithmetic set and one seed; this is a systems demonstration, not a reasoning benchmark.','One held-out split; no significance claim.','Training uses a pretrained Qwen model with LoRA, not from-scratch pretraining.','Evaluation exact-match requires the explicit <answer> tag.']}
    (run/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    (run/'training-config.json').write_text(json.dumps(args.to_dict(),indent=2,default=str)+'\n')
    (run/'dataset.json').write_text(json.dumps({'train':[{'expression':x,'answer':y} for x,y in TRAIN],'heldout':[{'expression':x,'answer':y} for x,y in HELDOUT]},indent=2)+'\n')
    with (ROOT/'logs/grpo-qwen05b-01.log').open('a') as f:
        f.write(json.dumps({'event':'training_complete','global_step':trainer.state.global_step,'training_seconds':train_s,'base_accuracy':base_eval['accuracy'],'post_accuracy':post['accuracy'],'peak_allocated_mib':result['gpu_peak_allocated_mib']})+'\n')
    print(json.dumps({k:result[k] for k in ['execution_device','optimizer_steps','training_seconds','accuracy_delta','gpu_peak_allocated_mib']},indent=2))

if __name__=='__main__': main()

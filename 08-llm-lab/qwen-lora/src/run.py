"""Offline Qwen LoRA adapting short commands to three action labels."""
import json
from pathlib import Path
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

root = Path(__file__).resolve().parents[1]
(root/'results').mkdir(exist_ok=True)
torch.set_num_threads(4)
torch.manual_seed(42)
rng = random.Random(42)
model_id = 'Qwen/Qwen2.5-0.5B-Instruct'
revision = '7ae557604adf67be50417f59c2c2f167def9a775'
tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision,local_files_only=True)
base = AutoModelForCausalLM.from_pretrained(model_id,revision=revision,local_files_only=True,dtype=torch.float32)
model = get_peft_model(base,LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],
                                       task_type='CAUSAL_LM'))
model.print_trainable_parameters()
templates = {
    'NAVIGATE': ['Drive to {}.','Travel to {}.','Head toward {}.'],
    'INSPECT': ['Scan {} for defects.','Check {} visually.','Inspect {}.'],
    'STOP': ['Stop beside {}.','Halt near {}.','Freeze in front of {}.'],
}
train = [(t.format(obj),action) for action,group in templates.items() for t in group
         for obj in ('bay two','the pallet','station five','the blue bin')]
test = [
    ('Proceed to the south door.','NAVIGATE'), ('Go to dock seven.','NAVIGATE'),
    ('Look for damage on the gripper.','INSPECT'), ('Examine the wheel closely.','INSPECT'),
    ('Come to a standstill at the marker.','STOP'),('Cease movement by the loading ramp.','STOP'),
]
def prompt(cmd):
    return tokenizer.apply_chat_template([
        {'role':'system','content':'Classify this robot command. Reply with exactly one label: NAVIGATE, INSPECT, or STOP.'},
        {'role':'user','content':cmd}], tokenize=False,add_generation_prompt=True)
def assignment(cmd, action):
    inp = tokenizer(prompt(cmd),add_special_tokens=False).input_ids
    out = tokenizer(action+tokenizer.eos_token,add_special_tokens=False).input_ids
    return inp+out,[-100]*len(inp)+out
def evaluate():
    model.eval()
    rows=[]
    with torch.inference_mode():
        for cmd,action in test:
            x=tokenizer(prompt(cmd),return_tensors='pt',add_special_tokens=False)
            seq=model.generate(**x,do_sample=False,max_new_tokens=8,pad_token_id=tokenizer.eos_token_id)
            rows.append(dict(command=cmd,target=action,prediction=tokenizer.decode(
                seq[0,x.input_ids.shape[1]:],skip_special_tokens=True).strip()))
    return rows
before=evaluate()
print('BASELINE',json.dumps(before),flush=True)
optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.0005)
losses=[]
for epoch in range(2):
    rng.shuffle(train)
    model.train()
    for i in range(0,len(train),3):
        batch=[assignment(*row) for row in train[i:i+3]]
        length=max(len(ids) for ids,_ in batch)
        inputs=torch.tensor([ids+[tokenizer.pad_token_id]*(length-len(ids)) for ids,_ in batch])
        labels=torch.tensor([labels+[-100]*(length-len(labels)) for _,labels in batch])
        mask=inputs.ne(tokenizer.pad_token_id)
        optimizer.zero_grad()
        loss=model(input_ids=inputs,attention_mask=mask,labels=labels).loss
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        print(f'Step {len(losses):02d}  Loss {losses[-1]:.5f}',flush=True)
after=evaluate()
model.save_pretrained(root/'results/adapter')
results=dict(before=before,after=after,losses=losses,train=train)
(root/'results/experiment.json').write_text(json.dumps(results,indent=2))
metrics=dict(train_examples=len(train),test_examples=len(test),optimizer_steps=len(losses),
             trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
             baseline_exact_match=sum(r['target']==r['prediction'] for r in before),
             adapter_exact_match=sum(r['target']==r['prediction'] for r in after))
(root/'metrics.json').write_text(json.dumps(metrics,indent=2))
print(metrics)

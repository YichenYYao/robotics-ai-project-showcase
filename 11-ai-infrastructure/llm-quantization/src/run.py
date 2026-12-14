"""Compare FP32 with INT8 dynamic quantization of transformer linear layers."""
from pathlib import Path
import json
import re
import tempfile
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

root=Path(__file__).resolve().parents[1]
(root/'results').mkdir(exist_ok=True)
torch.set_num_threads(4)
torch.backends.quantized.engine='x86'
name='Qwen/Qwen2.5-0.5B-Instruct'
tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(name,local_files_only=True,dtype=torch.float32).eval()
queries=[('What is 2 plus 3? Reply with a number.','5'),
         ('Name the SI unit of force. Reply with one word.','newton'),
         ('What is the capital of France? Reply with one word.','paris'),
         ('What is the opposite of hot? Reply with one word.','cold')]
def encode(question):
    return tok(tok.apply_chat_template([{'role':'user','content':question}],tokenize=False,
                                       add_generation_prompt=True),return_tensors='pt')
def measure(m):
    rows=[]
    with tempfile.TemporaryFile() as state:
        torch.save(m.state_dict(),state)
        state_bytes=state.tell()
    with torch.inference_mode():
        m.generate(**encode('Say hello.'),max_new_tokens=6,pad_token_id=tok.eos_token_id)
        for question,target in queries:
            inputs=encode(question)
            start=time.perf_counter()
            out=m.generate(**inputs,max_new_tokens=16,min_new_tokens=16,do_sample=False,pad_token_id=tok.eos_token_id)
            latency=time.perf_counter()-start
            generated=out[0,inputs.input_ids.shape[1]:]
            answer=tok.decode(generated,skip_special_tokens=True).strip()
            with torch.inference_mode():
                first_start=time.perf_counter()
                m(**inputs,use_cache=True,logits_to_keep=1)
                prefill=time.perf_counter()-first_start
            rows.append(dict(prompt=question,answer=answer,target=target,latency_s=latency,
                             prefill_s=prefill,tokens=len(generated),
                             expected_word=bool(re.search(rf'\b{target}\b',answer,re.I))))
    return dict(serialized_state_bytes=state_bytes, rows=rows)
result={'FP32':measure(model)}
targets={f'model.layers.{i}.{block}.{layer}' for i in range(model.config.num_hidden_layers)
         for block,layers in [('self_attn',['q_proj','k_proj','v_proj','o_proj']),
                              ('mlp',['gate_proj','up_proj','down_proj'])] for layer in layers}
torch.ao.quantization.quantize_dynamic(model, targets, dtype=torch.qint8,inplace=True)
count=sum(isinstance(layer,torch.ao.nn.quantized.dynamic.Linear) for layer in model.modules())
assert count==len(targets), (count,len(targets))
result['Dynamic INT8']=measure(model)
(root/'results/benchmark.json').write_text(json.dumps(result,indent=2))
metrics={mode:dict(serialized_state_mib=record['serialized_state_bytes']/2**20,
                   tokens_per_second=sum(r['tokens'] for r in record['rows'])/sum(r['latency_s'] for r in record['rows']),
                   mean_latency_s=sum(r['latency_s'] for r in record['rows'])/len(queries),
                   mean_prefill_s=sum(r['prefill_s'] for r in record['rows'])/len(queries),
                   expected_word_hits=sum(r['expected_word'] for r in record['rows'])) for mode,record in result.items()}
metrics['quantized_linear_layers']=count
(root/'metrics.json').write_text(json.dumps(metrics,indent=2))
print(json.dumps(metrics,indent=2))

#!/usr/bin/env python3
"""Create an isolated ACT checkpoint with sequence positional embeddings interpolated to chunk_size=25."""
import json, pathlib, shutil
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
root=pathlib.Path(__file__).resolve().parents[1]
src=root/'runs/act-100k-cpu-resume-01/checkpoints/100000/pretrained_model'
out=root/'runs/act-100k-base-adapted-chunk25-20261213'
if out.exists(): raise SystemExit(f'Refusing existing output: {out}')
out.mkdir(parents=True)
for name in ('config.json','policy_postprocessor.json','policy_postprocessor_step_0_unnormalizer_processor.safetensors','policy_preprocessor.json','policy_preprocessor_step_3_normalizer_processor.safetensors'):
    shutil.copy2(src/name,out/name)
state=load_file(str(src/'model.safetensors'))
for key,target_length in [('model.decoder_pos_embed.weight',25),('model.vae_encoder_pos_enc',27)]:
    tensor=state[key]
    if tensor.ndim==2:
        state[key]=F.interpolate(tensor.T.unsqueeze(0),size=target_length,mode='linear',align_corners=True).squeeze(0).T.contiguous()
    elif tensor.ndim==3:
        state[key]=F.interpolate(tensor.transpose(1,2),size=target_length,mode='linear',align_corners=True).transpose(1,2).contiguous()
    else: raise ValueError((key,tensor.shape))
save_file(state,str(out/'model.safetensors'))
config=json.load(open(out/'config.json')); config['chunk_size']=25; config['n_action_steps']=25
json.dump(config,open(out/'config.json','w'),indent=2)
meta={'source':str(src.relative_to(root)),'output':str(out.relative_to(root)),'transforms':{'model.decoder_pos_embed.weight':'linear interpolation 100->25','model.vae_encoder_pos_enc':'linear interpolation 102->27'},'purpose':'architecture-compatible initialization for chunk_size=25 fine-tuning','device':'CPU checkpoint transformation'}
json.dump(meta,open(out/'adaptation.json','w'),indent=2)
print(json.dumps(meta,indent=2))

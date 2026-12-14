"""Complete metrics and attention export from a finished, already-saved training checkpoint."""
import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from train_gpt import TinyGPT


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--run',type=Path,required=True)
    a=ap.parse_args()
    cp=torch.load(a.run/'model.pt',map_location='cpu',weights_only=False)
    tok=json.loads((a.run/'tokenizer.json').read_text())
    stoi={k:int(v) for k,v in tok['stoi'].items()}
    chars=sorted(stoi,key=stoi.get)
    text=a.data.read_text(encoding='utf-8')
    ids=torch.tensor([stoi[c] for c in text],dtype=torch.long)
    n_train=int(len(ids)*.8);n_val=int(len(ids)*.1);test=ids[n_train+n_val:]
    model=TinyGPT(cp['vocab_size'],**cp['model_config'])
    model.load_state_dict(cp['model']);model.eval()
    block=cp['model_config']['block_size'];losses=[]
    with torch.inference_mode():
        for i in range(0,len(test)-block,block):
            loss=model(test[i:i+block][None,:],test[i+1:i+block+1][None,:])[1]
            losses.append(float(loss))
        prompt=torch.tensor([[stoi[c] for c in 'ROMEO:']],dtype=torch.long)
        _,_,attention=model(prompt,need_attention=True)
    np.save(a.run/'attention-sample.npy',attention[0,0].detach().cpu().numpy())
    rows=list(csv.DictReader((a.run/'training.csv').open()))
    initial,final=rows[0],rows[-1]
    metrics={
      'training_steps':int(final['step']),'seed':int(cp['seed']),'device':'CPU',
      'parameter_count':sum(p.numel() for p in model.parameters()),'vocabulary_size':cp['vocab_size'],
      'characters':len(ids),'train_characters':n_train,'validation_characters':n_val,
      'test_characters':len(ids)-n_train-n_val,
      'initial_train_loss':float(initial['train_loss']),'initial_validation_loss':float(initial['validation_loss']),
      'initial_test_loss_estimate':float(initial['test_loss']),
      'final_train_loss':float(final['train_loss']),'final_validation_loss':float(final['validation_loss']),
      'final_test_loss_estimate':float(final['test_loss']),
      'final_test_loss_chunk_mean':float(np.mean(losses)),
      'final_test_bits_per_character':float(np.mean(losses)/math.log(2)),
      'training_elapsed_seconds':float(final['elapsed_seconds']),
      'torch_version':torch.__version__,'split':'ordered contiguous 80/10/10',
      'test_evaluation':'Non-overlapping full-block chunks of the held-out tail; reported alongside the randomized-batch estimate logged during training.',
      'artifact_recovery_utc':datetime.now(timezone.utc).isoformat(timespec='seconds')
    }
    (a.run/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()

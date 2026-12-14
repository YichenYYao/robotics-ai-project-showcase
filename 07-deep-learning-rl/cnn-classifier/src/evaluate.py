#!/usr/bin/env python3
"""Export held-out predictions from the final saved checkpoint (no retraining)."""
import csv,sys,json
from pathlib import Path
import torch
from train import ROOT,SmallCNN,get_data

run=Path(sys.argv[1]).resolve();cfg=json.loads((ROOT/'configs/train.json').read_text());torch.set_num_threads(cfg['cpu_threads'])
if torch.cuda.is_available():raise RuntimeError('GPU visible; refusing to use it for evaluation')
x,y,xt,yt,mean,std,digest=get_data(ROOT/'data')
ckpt=torch.load(run/'checkpoints/epoch-04.pt',map_location='cpu',weights_only=False);model=SmallCNN();model.load_state_dict(ckpt['model_state_dict']);model.eval()
matrix=torch.zeros((10,10),dtype=torch.int64);correct=0;count=0
with open(run/'metrics/predictions.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['sample_index','true_label','true_class','predicted_label','predicted_class','confidence'])
 with torch.inference_mode():
  for start in range(0,len(xt),512):
   logits=model(xt[start:start+512]);prob=torch.softmax(logits,dim=1);conf,pred=prob.max(dim=1)
   for offset,(true,p,c) in enumerate(zip(yt[start:start+512].tolist(),pred.tolist(),conf.tolist())):
    i=start+offset;w.writerow([i,true,ckpt['classes'][true],p,ckpt['classes'][p],f'{c:.7f}']);matrix[true,p]+=1;correct+=int(true==p);count+=1
reference=torch.from_numpy(__import__('numpy').load(run/'metrics/confusion-matrix.npy'));matches=bool(torch.equal(matrix,reference))
result={'test_samples':count,'test_accuracy':correct/count,'confusion_matrix_matches_training_artifact':matches,'dataset_md5':digest,'device':'CPU','images_exported':False}
(run/'metrics/post-run-evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
if not matches:raise SystemExit('independent evaluation confusion matrix differs from training artifact')

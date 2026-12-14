#!/usr/bin/env python3
"""Recover final run metadata from the saved log/checkpoint after writer failure."""
import hashlib,json,sys
from pathlib import Path
import torch
from train import ROOT,SmallCNN
run=Path(sys.argv[1]).resolve();cfg=json.loads((ROOT/'configs/train.json').read_text());rows=[]
for line in (run/'training.log').read_text().splitlines():
 if line.startswith('{'):rows.append(json.loads(line))
if len(rows)!=cfg['epochs']:raise RuntimeError(f'Expected {cfg["epochs"]} epoch rows, found {len(rows)}')
state=torch.load(run/'checkpoints/epoch-04.pt',map_location='cpu',weights_only=False);model=SmallCNN();model.load_state_dict(state['model_state_dict'])
h=hashlib.md5()
with (ROOT/'data/cifar-10-python.tar.gz').open('rb') as f:
 for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
digest=h.hexdigest()
if digest!='c58f30108f718f92721af3b95e74349a':raise RuntimeError('Dataset MD5 differs from official record')
matrix=__import__('numpy').loadtxt(run/'metrics/confusion-matrix.csv',delimiter=',',dtype=int);evaluation=json.loads((run/'metrics/post-run-evaluation.json').read_text())
if not evaluation['confusion_matrix_matches_training_artifact']:raise RuntimeError('Recovered evaluation mismatch')
metrics={'execution':'GMU workstation CPU','model':'SmallCNN custom implementation; random initialization','parameters':sum(p.numel() for p in model.parameters()),'device':'CPU','gpu_used':False,'torch':torch.__version__,'python':__import__('platform').python_version(),'dataset':'CIFAR-10 official Python archive via verified BrainChip mirror','dataset_archive_md5':digest,'train_samples':50000,'test_samples':10000,'class_names':cfg['classes'],'config':cfg,'epochs':rows,'final_test_accuracy':evaluation['test_accuracy'],'test_loss':rows[-1]['test_loss'],'confusion_matrix_accuracy':float(matrix.trace()/matrix.sum()),'confusion_matrix':'confusion-matrix.csv','independent_evaluation':'post-run-evaluation.json','epoch_compute_time_s':sum(x['epoch_s'] for x in rows),'total_wall_elapsed_s':None,'recovery_note':'The original run completed all four epochs and saved checkpoints/confusion matrix, then failed while writing its final metrics JSON because the archive digest was scoped inside the loader. This metadata was reconstructed from saved logs, checkpoint and an independent held-out prediction pass; training was not repeated.'}
out=run/'metrics/metrics.json'
if out.exists():raise FileExistsError(f'Refusing to overwrite {out}')
out.write_text(json.dumps(metrics,indent=2)+'\n');print(json.dumps({'final_test_accuracy':metrics['final_test_accuracy'],'epoch_compute_time_s':metrics['epoch_compute_time_s'],'metrics_path':str(out)},indent=2))

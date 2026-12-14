#!/usr/bin/env python3
"""Train a small CNN from random initialization on the official CIFAR-10 release."""
import argparse,hashlib,json,os,pickle,random,subprocess,sys,tarfile,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'configs/train.json').read_text())
CLASSES=['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
class SmallCNN(nn.Module):
 def __init__(self):
  super().__init__();self.features=nn.Sequential(
   nn.Conv2d(3,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(inplace=True),nn.MaxPool2d(2),
   nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(inplace=True),nn.MaxPool2d(2),
   nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128),nn.ReLU(inplace=True),nn.MaxPool2d(2),
   nn.Flatten(),nn.Linear(128*4*4,256),nn.ReLU(inplace=True),nn.Dropout(.2))
  self.classifier=nn.Linear(256,10)
 def forward(self,x):return self.classifier(self.features(x))

def get_data(data_dir):
 folder=data_dir/'cifar-10-batches-py';archive=data_dir/'cifar-10-python.tar.gz';data_dir.mkdir(parents=True,exist_ok=True)
 if not archive.exists() and not folder.exists():subprocess.run([sys.executable,str(ROOT/'src/download_dataset.py'),'--output',str(archive)],check=True)
 digest='not-available'
 if archive.exists():
  hasher=hashlib.md5()
  with archive.open('rb') as f:
   for block in iter(lambda:f.read(4*1024*1024),b''):hasher.update(block)
  digest=hasher.hexdigest()
  if digest!='c58f30108f718f92721af3b95e74349a':raise RuntimeError(f'CIFAR archive MD5 mismatch: {digest}')
 if not folder.exists():
  with tarfile.open(archive,'r:gz') as tf:
   base=data_dir.resolve()
   for member in tf.getmembers():
    target=(data_dir/member.name).resolve()
    if base not in target.parents and target!=base:raise RuntimeError('Unsafe archive member path')
   tf.extractall(data_dir,filter='data')
 def load(name):
  with open(folder/name,'rb') as f:o=pickle.load(f,encoding='bytes')
  x=o[b'data'].reshape(-1,3,32,32).astype('float32')/255.;y=np.asarray(o[b'labels'],dtype='int64');return x,y
 tx=[];ty=[]
 for i in range(1,6):x,y=load(f'data_batch_{i}');tx.append(x);ty.append(y)
 train=np.concatenate(tx);labels=np.concatenate(ty);test,targets=load('test_batch')
 mean=train.mean(axis=(0,2,3),keepdims=True);std=train.std(axis=(0,2,3),keepdims=True)
 train=(train-mean)/std;test=(test-mean)/std
 return torch.from_numpy(train),torch.from_numpy(labels),torch.from_numpy(test),torch.from_numpy(targets),mean.reshape(3).tolist(),std.reshape(3).tolist(),digest

def evaluate(model,loader,device):
 model.eval();lossfn=nn.CrossEntropyLoss();loss=0.;correct=0;n=0;matrix=np.zeros((10,10),dtype=np.int64)
 with torch.inference_mode():
  for x,y in loader:
   x=x.to(device);y=y.to(device);logits=model(x);loss+=lossfn(logits,y).item()*len(y);pred=logits.argmax(1);correct+=(pred==y).sum().item();n+=len(y)
   for a,b in zip(y.cpu().numpy(),pred.cpu().numpy()):matrix[a,b]+=1
 return loss/n,correct/n,matrix

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run-dir',type=Path,required=True);a=ap.parse_args();run=a.run_dir.resolve();run.mkdir(parents=True,exist_ok=False)
 cfg=CFG;random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.set_num_threads(cfg['cpu_threads'])
 if torch.cuda.is_available():raise RuntimeError('GPU became visible: abort CPU-only run rather than contend with user GPU jobs')
 device=torch.device('cpu');(run/'checkpoints').mkdir();(run/'metrics').mkdir()
 start=time.time();x,y,xt,yt,mean,std,digest=get_data(ROOT/'data');train=DataLoader(TensorDataset(x,y),batch_size=cfg['batch_size'],shuffle=True,num_workers=0);test=DataLoader(TensorDataset(xt,yt),batch_size=512,shuffle=False,num_workers=0)
 model=SmallCNN().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);criterion=nn.CrossEntropyLoss();history=[];step=0
 log=run/'training.log'
 with log.open('w') as fp:
  fp.write(f"device=cpu cuda_visible={torch.cuda.is_available()} threads={cfg['cpu_threads']} train={len(x)} test={len(xt)}\n");fp.flush()
  for epoch in range(1,cfg['epochs']+1):
   model.train();running=0.;seen=0;epoch_start=time.time()
   for bx,by in train:
    bx=bx.to(device);by=by.to(device);optimizer.zero_grad(set_to_none=True);out=model(bx);loss=criterion(out,by);loss.backward();optimizer.step();running+=loss.item()*len(by);seen+=len(by);step+=1
   train_loss=running/seen;train_eval_loss,train_acc,_=evaluate(model,DataLoader(TensorDataset(x,y),batch_size=512,shuffle=False),device);test_loss,test_acc,matrix=evaluate(model,test,device)
   row={'epoch':epoch,'steps':step,'train_loss_online':train_loss,'train_loss_eval':train_eval_loss,'train_accuracy':train_acc,'test_loss':test_loss,'test_accuracy':test_acc,'epoch_s':time.time()-epoch_start}
   history.append(row);fp.write(json.dumps(row)+'\n');fp.flush();print(json.dumps(row),flush=True)
   torch.save({'epoch':epoch,'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),'config':cfg,'classes':CLASSES,'mean':mean,'std':std},run/'checkpoints'/f'epoch-{epoch:02d}.pt')
  np.save(run/'metrics/confusion-matrix.npy',matrix)
  np.savetxt(run/'metrics/confusion-matrix.csv',matrix,delimiter=',',fmt='%d')
  metrics={'execution':'GMU workstation CPU','model':'SmallCNN custom implementation; random initialization','parameters':sum(p.numel() for p in model.parameters()),'device':'CPU','gpu_used':False,'torch':torch.__version__,'python':__import__('platform').python_version(),'dataset':'CIFAR-10 official Python archive','dataset_archive_md5':digest,'train_samples':len(x),'test_samples':len(xt),'class_names':CLASSES,'normalization':{'mean':mean,'std':std},'config':cfg,'epochs':history,'final_test_accuracy':history[-1]['test_accuracy'],'elapsed_s':time.time()-start,'confusion_matrix':'metrics/confusion-matrix.csv'}
  (run/'metrics/metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');print(json.dumps({'final_test_accuracy':metrics['final_test_accuracy'],'elapsed_s':metrics['elapsed_s'],'parameters':metrics['parameters'],'device':'CPU'},indent=2),flush=True)
if __name__=='__main__':main()

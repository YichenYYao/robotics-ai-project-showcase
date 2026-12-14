#!/usr/bin/env python3
"""Fetch the CIFAR-10 mirror with bounded parallel HTTP ranges and verify MD5."""
import argparse,concurrent.futures,hashlib,math,os,urllib.request
from pathlib import Path
URL='https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz'
EXPECTED='c58f30108f718f92721af3b95e74349a'
CHUNK=8*1024*1024
WORKERS=4

def digest(path):
 h=hashlib.md5()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output.resolve();out.parent.mkdir(parents=True,exist_ok=True)
 if out.exists():
  actual=digest(out)
  if actual==EXPECTED:print(f'already verified: {actual}');return
  raise FileExistsError(f'Refusing to overwrite existing non-verified archive: {out} ({actual})')
 request=urllib.request.Request(URL,method='HEAD',headers={'User-Agent':'Robotics-AI-Portfolio/1.0'})
 with urllib.request.urlopen(request,timeout=30) as r:total=int(r.headers['Content-Length'])
 count=math.ceil(total/CHUNK);parts=out.parent/'cifar-download-parts-v1';parts.mkdir(exist_ok=False)
 def fetch(i):
  start=i*CHUNK;end=min(total-1,start+CHUNK-1);path=parts/f'part-{i:03d}.bin'
  req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}','User-Agent':'Robotics-AI-Portfolio/1.0'})
  with urllib.request.urlopen(req,timeout=120) as r:
   if r.status!=206:raise RuntimeError(f'Range {i}: HTTP {r.status}')
   data=r.read()
  if len(data)!=end-start+1:raise RuntimeError(f'Range {i}: expected {end-start+1} bytes, got {len(data)}')
  with open(path,'xb') as f:f.write(data)
  print(f'chunk {i+1}/{count}: {len(data)} bytes',flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
  futures=[pool.submit(fetch,i) for i in range(count)]
  for f in concurrent.futures.as_completed(futures):f.result()
 staged=out.with_suffix(out.suffix+'.assembled')
 with open(staged,'xb') as dst:
  for i in range(count):
   with open(parts/f'part-{i:03d}.bin','rb') as src:
    for block in iter(lambda:src.read(4*1024*1024),b''):dst.write(block)
 if staged.stat().st_size!=total:raise RuntimeError('assembled file size mismatch; preserved chunk files')
 actual=digest(staged)
 if actual!=EXPECTED:raise RuntimeError(f'MD5 mismatch {actual}; preserved staged file and chunks')
 os.rename(staged,out);print(f'archive verified: {out.stat().st_size} bytes md5={actual}',flush=True)
if __name__=='__main__':main()

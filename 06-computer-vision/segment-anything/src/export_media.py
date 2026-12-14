#!/usr/bin/env python3
import json, subprocess
from pathlib import Path
from PIL import Image
root=Path(__file__).resolve().parents[1]
run=root/'runs/sam21-baseplus-carla-01'
media=root/'media'
(media/'screenshots').mkdir(parents=True,exist_ok=True)
(media/'thumbnails').mkdir(parents=True,exist_ok=True)
captions=[
 'Actual CARLA RGB simulator frame with the positive point prompt placed on the foreground vehicle.',
 'SAM 2.1 best mask proposal from a single positive point; score and post-encoding inference time are from the run.',
 'Actual point-prompt result with two positive and two negative image-coordinate prompts.',
 'Highest-scoring SAM 2.1 foreground vehicle mask overlaid on the simulator image.',
 'Lossless binary output mask rendered as a standalone result visualization.',
 'Measured image-encoder time, prompt decoding time, proposal score, mask coverage and peak allocated VRAM.'
]
names=['input-point-prompt','positive-only-proposal','positive-negative-prompts','final-vehicle-mask','binary-mask-output','inference-metrics']
sources=['input-and-positive-prompts','positive-only-mask','positive-negative-prompts','final-vehicle-mask','binary-mask-output','inference-metrics']
files=[]
for i,(name,source,caption) in enumerate(zip(names,sources,captions),1):
 src=run/'screenshots'/f'{i:02d}-{source}.png'
 if not src.exists(): raise FileNotFoundError(src)
 dst=media/'screenshots'/f'{i:02d}-{name}.png'
 with Image.open(src) as im:
  im.convert('RGB').save(dst,optimize=True)
  im.convert('RGB').save(media/'screenshots'/f'{i:02d}-{name}.webp','WEBP',quality=88,method=6)
  thumb=im.convert('RGB'); thumb.thumbnail((480,270),Image.Resampling.LANCZOS); thumb.save(media/'thumbnails'/f'{i:02d}-{name}.webp','WEBP',quality=82,method=6)
 files.append({'png':f'media/screenshots/{i:02d}-{name}.png','webp':f'media/screenshots/{i:02d}-{name}.webp','thumbnail':f'media/thumbnails/{i:02d}-{name}.webp','caption':caption})
(media/'screenshot-captions.json').write_text(json.dumps(files,indent=2)+'\n')
concat=run/'demo-frames.txt'
with concat.open('w') as f:
 for item in sorted((media/'screenshots').glob('*.png')): f.write(f"file '{item.relative_to(root).as_posix()}'\nduration 3\n")
 f.write(f"file '{sorted((media/'screenshots').glob('*.png'))[-1].relative_to(root).as_posix()}'\n")
subprocess.run(['ffmpeg','-y','-v','error','-f','concat','-safe','0','-i',str(concat),'-r','30','-c:v','libx264','-preset','medium','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(media/'demo.mp4')],check=True)
probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,r_frame_rate','-show_entries','format=duration','-of','json',str(media/'demo.mp4')]))
(run/'demo-probe.json').write_text(json.dumps(probe,indent=2)+'\n')
print('screenshots',len(files),'demo',probe)

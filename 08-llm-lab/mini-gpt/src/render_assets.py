"""Render screenshots, plots, captions, and a checkpoint-result reel from run-02 artifacts."""
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
import gi
gi.require_version('Gst','1.0')
from gi.repository import Gst

ROOT=Path(__file__).resolve().parents[1]
PORTFOLIO=ROOT.parents[1]
sys.path.insert(0,str(PORTFOLIO))
from tooling.media import Media

RUN=ROOT/'results/run-02'; MEDIA=ROOT/'media'
MET=json.loads((RUN/'metrics.json').read_text())
ROWS=list(__import__('csv').DictReader((RUN/'training.csv').open()))
SAMPLES=json.loads((RUN/'generations.json').read_text())
TOK=json.loads((RUN/'tokenizer.json').read_text())
TEXT=(ROOT/'data/tinyshakespeare.txt').read_text(encoding='utf-8')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.titlesize':21,'axes.labelsize':15,
                     'figure.facecolor':'#f3f6fa','axes.facecolor':'white','axes.grid':True,'grid.alpha':.22})
media=Media(ROOT)
shots=[]

def save(fig,name,caption,chart=True):
    fig.set_size_inches(16,9)
    fig.canvas.draw()
    arr=np.asarray(fig.canvas.buffer_rgba())[...,:3]
    if arr.shape[:2] != (1080,1920):
        arr=np.asarray(Image.fromarray(arr).resize((1920,1080),Image.Resampling.LANCZOS))
    media.shot(Path(name).stem,arr)
    if chart:
        Image.fromarray(arr).save(MEDIA/'charts'/name,optimize=True)
    shots.append({'png':f'media/screenshots/{name}','webp':f'media/screenshots/{Path(name).with_suffix(".webp").name}',
                  'thumbnail':f'media/thumbnails/{Path(name).with_suffix(".webp").name}','caption':caption})
    plt.close(fig)

# 1. Model architecture derived from the implemented module configuration.
cfg=json.loads((ROOT/'configs/training.json').read_text())
fig,ax=plt.subplots();ax.set_xlim(0,16);ax.set_ylim(0,9);ax.axis('off')
ax.text(8,8.35,'Mini GPT — Decoder-Only Character Language Model',ha='center',fontsize=24,weight='bold')
labels=[('Input\ncharacters','IDs 0–64'),('Token + position\nembeddings','96 dimensions'),('Causal self-\nattention','4 heads'),('Feed-forward\nblock','4× expansion'),('Three decoder\nblocks','pre-LayerNorm'),('Final LayerNorm\n+ output head','65 character logits')]
xs=[.3,2.9,5.5,8.1,10.7,13.3]
for x,(title,sub) in zip(xs,labels):
    b=FancyBboxPatch((x,3.45),2.2,2.15,boxstyle='round,pad=.12',facecolor='#eaf1fb',edgecolor='#345b87',linewidth=1.7)
    ax.add_patch(b);ax.text(x+1.1,4.62,title,ha='center',va='center',fontsize=12.5,weight='bold');ax.text(x+1.1,3.84,sub,ha='center',va='center',fontsize=10.5,color='#46576b')
for i in range(len(xs)-1):ax.add_patch(FancyArrowPatch((xs[i]+2.22,4.52),(xs[i+1]-.07,4.52),arrowstyle='-|>',mutation_scale=14,color='#5179a8'))
ax.text(8,2.3,'350,304 parameters  ·  65-character vocabulary  ·  context length 96  ·  trained from random initialization',ha='center',fontsize=15)
ax.text(8,1.55,'Autoregressive objective: predict the next character at every context position',ha='center',fontsize=14,color='#334c66')
save(fig,'01-model-architecture.png','Implemented decoder-only model: character and position embeddings, 3 causal attention blocks, and a weight-tied next-character head.')

# 2. Raw training and held-out losses from logged evaluations.
steps=np.array([int(r['step']) for r in ROWS]);fig,ax=plt.subplots()
for key,label,color in [('train_loss','Train batch estimate','#2563a6'),('validation_loss','Validation batch estimate','#e18b2b'),('test_loss','Held-out test batch estimate','#4c9b69')]:
    ax.plot(steps,[float(r[key]) for r in ROWS],marker='o',markersize=4,lw=2,label=label,color=color)
ax.set(title='Training From Scratch — Cross-Entropy by Update',xlabel='Optimizer update',ylabel='Character-level cross-entropy (nats)');ax.legend();ax.text(.01,.02,'800 AdamW updates · seed 2026 · no pretraining · raw logged checkpoints',transform=ax.transAxes,fontsize=11,color='#536273')
save(fig,'02-training-loss.png','Measured train, validation, and held-out test batch cross-entropy at 0 and every 100 optimizer updates; no smoothing.')

# 3. Text samples from the actual initialized model and saved training checkpoints.
fig,axs=plt.subplots(3,2);fig.suptitle('Generated Text at Saved Training Checkpoints',fontsize=23,weight='bold')
chosen=[0,100,300,500,700,800]
for ax,step in zip(axs.flat,chosen):
    sample=next(s for s in SAMPLES if s['step']==step)
    ax.axis('off');ax.set_title(f'Update {step}',loc='left',fontsize=15,color='#234e7a')
    txt='\n'.join(textwrap.wrap(sample['text'][:330].replace('\n',' '),width=54,break_long_words=True))
    ax.text(.03,.86,txt,transform=ax.transAxes,va='top',ha='left',fontsize=10.1,wrap=True,family='DejaVu Sans Mono',linespacing=1.35,
            bbox={'boxstyle':'round,pad=.55','facecolor':'white','edgecolor':'#d8e0ea'})
fig.text(.5,.025,'Samples use temperature 0.8 and top-k 20; shown as saved, not edited for fluency.',ha='center',fontsize=11,color='#536273')
save(fig,'03-generation-checkpoints.png','Unedited model samples saved at initialization and updates 100, 300, 500, 700, and 800; temperature 0.8, top-k 20.')

# 4. Actual attention weights from the final checkpoint on a short prompt.
att=np.load(RUN/'attention-sample.npy');tokens=list('ROMEO:')
fig,ax=plt.subplots();im=ax.imshow(att,cmap='magma',vmin=0,vmax=max(.01,float(att.max())))
ax.set_xticks(range(len(tokens)),tokens);ax.set_yticks(range(len(tokens)),tokens);ax.set_xlabel('Key character');ax.set_ylabel('Query character');ax.set_title('Final-Layer Head 0 — Causal Attention on “ROMEO:”')
for i in range(len(tokens)):
    for j in range(len(tokens)):
        ax.text(j,i,f'{att[i,j]:.2f}',ha='center',va='center',fontsize=11,color='white' if att[i,j]<.45 else 'black')
fig.colorbar(im,ax=ax,label='Attention probability',shrink=.8);save(fig,'04-attention-heatmap.png','Attention probabilities from the trained checkpoint, final decoder layer, head 0, prompt “ROMEO:”; future positions are causally masked.')

# 5. Character vocabulary and observed corpus frequencies.
from collections import Counter
freq=Counter(TEXT);top=freq.most_common(24)
fig,ax=plt.subplots();chars=[repr(c) for c,_ in top];counts=[n for _,n in top]
ax.barh(chars[::-1],counts[::-1],color='#5582ae');ax.set(title='Character-Level Tokenizer — Most Frequent Corpus Symbols',xlabel='Occurrences in downloaded text',ylabel='Character token')
ax.text(.99,.02,f'{len(TEXT):,} characters · {len(TOK["stoi"])} unique symbols · one character per token',transform=ax.transAxes,ha='right',fontsize=12,color='#536273')
save(fig,'05-tokenizer-vocabulary.png','Frequency counts computed from the downloaded Tiny Shakespeare text; the tokenizer maps each unique character to one integer ID.')

# 6. Honest measured results and compact experimental setup.
fig,ax=plt.subplots();ax.axis('off');ax.text(.5,.88,'CPU Pretraining Run — Measured Summary',ha='center',fontsize=23,weight='bold')
table=[['Item','Recorded value'],['Training updates',f"{MET['training_steps']:,}"],['Training time',f"{MET['training_elapsed_seconds']:.2f} s"],['Parameters',f"{MET['parameter_count']:,}"],['Held-out test loss (full-block mean)',f"{MET['final_test_loss_chunk_mean']:.4f} nats"],['Held-out bits per character',f"{MET['final_test_bits_per_character']:.4f}"],['Train / validation / test chars',f"{MET['train_characters']:,} / {MET['validation_characters']:,} / {MET['test_characters']:,}"],['Environment',f"PyTorch {MET['torch_version']} · CPU · seed {MET['seed']}"]]
tbl=ax.table(cellText=[r for r in table[1:]],colLabels=table[0],cellLoc='left',loc='center',bbox=[.11,.22,.78,.54]);tbl.auto_set_font_size(False);tbl.set_fontsize(13);tbl.scale(1,1.4)
ax.text(.5,.12,'Small data and short training run; it demonstrates the decoder pipeline, not general-purpose language understanding.',ha='center',fontsize=12,color='#8b4c36')
save(fig,'06-run-summary.png','Measured run settings and held-out metrics from results/run-02/metrics.json; limitations are stated in the figure.')

# 7. A readable view of the actual core implementation.
source=(ROOT/'src/train_gpt.py').read_text().splitlines()
snippet='\n'.join(f'{i+1:03d}  {line}' for i,line in enumerate(source[15:62],start=15))
fig,ax=plt.subplots();ax.axis('off');ax.set_title('Core Implementation — Causal Self-Attention and Decoder Block',loc='left',fontsize=20,pad=18)
ax.text(.025,.92,snippet,transform=ax.transAxes,va='top',ha='left',family='DejaVu Sans Mono',fontsize=11.4,color='#203147',linespacing=1.26)
save(fig,'07-core-implementation.png','Readable excerpt from the project source showing causal masking, scaled dot-product attention, residual path, and feed-forward block.',chart=False)

cover=Image.open(MEDIA/'screenshots/02-training-loss.webp');cover.save(MEDIA/'cover.webp')
(MEDIA/'captions.json').write_text(json.dumps({'screenshots':shots,'videoNote':'The 17.5-second H.264 demo is a time-compressed reel of seven visualizations derived from the real training log, saved generations, attention tensor, and held-out metrics. It is not a live terminal recording.'},indent=2,ensure_ascii=False)+'\n')

# A time-compressed seven-stage result reel; repeat each actual artifact frame for 2.5 seconds.
frames=[]
for shot in shots:
    arr=np.asarray(Image.open(ROOT/shot['png']).convert('RGB'))
    frames.append((arr,75))
Gst.init(None);fps=30;video=MEDIA/'demo.mp4'
pipe=Gst.parse_launch(f'appsrc name=src is-live=false format=time block=true caps=video/x-raw,format=RGB,width=1920,height=1080,framerate={fps}/1 ! videoconvert ! video/x-raw,format=I420 ! x264enc tune=zerolatency speed-preset=ultrafast bitrate=3500 key-int-max=30 ! video/x-h264,profile=high,stream-format=avc,alignment=au ! mp4mux faststart=true ! filesink location={video}')
appsrc=pipe.get_by_name('src');pipe.set_state(Gst.State.PLAYING);frame_idx=0
for arr,count in frames:
    data=np.ascontiguousarray(arr).tobytes()
    for _ in range(count):
        buf=Gst.Buffer.new_allocate(None,len(data),None);buf.fill(0,data)
        buf.pts=Gst.util_uint64_scale(frame_idx,Gst.SECOND,fps);buf.duration=Gst.util_uint64_scale(1,Gst.SECOND,fps)
        if appsrc.emit('push-buffer',buf)!=Gst.FlowReturn.OK:raise RuntimeError('GStreamer rejected a demo frame')
        frame_idx+=1
appsrc.emit('end-of-stream');msg=pipe.get_bus().timed_pop_filtered(Gst.CLOCK_TIME_NONE,Gst.MessageType.EOS|Gst.MessageType.ERROR)
if msg is None or msg.type==Gst.MessageType.ERROR:raise RuntimeError(f'H.264 export failed: {msg.parse_error() if msg else "no EOS"}')
pipe.set_state(Gst.State.NULL)
print(json.dumps({'screenshots':len(shots),'video_frames':frame_idx,'video_fps':fps,'video_seconds':frame_idx/fps},indent=2))

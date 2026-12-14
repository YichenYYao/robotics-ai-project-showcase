#!/usr/bin/env python3
"""Create export media directly from the completed training run artifacts."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/transformer-cpu-02"
MEDIA = ROOT / "media"
SCREEN = MEDIA / "screenshots"
CHARTS = MEDIA / "charts"
THUMBS = MEDIA / "thumbnails"
for p in (SCREEN, CHARTS, THUMBS):
    p.mkdir(parents=True, exist_ok=True)

summary = json.loads((RUN / "summary.json").read_text())
rows = [json.loads(x) for x in (RUN / "metrics.jsonl").read_text().splitlines() if x.strip()]
gen = (RUN / "generated.txt").read_text(encoding="utf-8")
attention = np.load(RUN / "attention_heads.npy")
text = (ROOT / "data/input.txt").read_text(encoding="utf-8")
vocab = sorted(set(text))
sample = list(text[int(.9*len(text)):int(.9*len(text))+128])

plt.rcParams.update({"figure.facecolor":"#101820", "axes.facecolor":"#17232e", "axes.edgecolor":"#65788a", "axes.labelcolor":"#d6e0ea", "xtick.color":"#c1ccd6", "ytick.color":"#c1ccd6", "text.color":"#eaf1f7", "font.family":"DejaVu Sans"})

def save(fig, name):
    fig.savefig(SCREEN / name, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)

fig, ax = plt.subplots(figsize=(19.2, 10.8))
ax.plot([r["step"] for r in rows], [r["train_loss"] for r in rows], lw=3, color="#48c9b0", marker="o", label="Train")
ax.plot([r["step"] for r in rows], [r["validation_loss"] for r in rows], lw=3, color="#f5b041", marker="o", label="Validation")
ax.set_title("Character-Level Transformer | Next-Character Cross-Entropy", fontsize=26, pad=18)
ax.set_xlabel("Optimizer step"); ax.set_ylabel("Cross-entropy loss (nats)"); ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=16)
ax.text(.98,.96,f"CPU · {summary['steps']:,} steps · seed {summary['seed']}\nFinal train {summary['final']['train_loss']:.3f} · validation {summary['final']['validation_loss']:.3f}",transform=ax.transAxes,ha="right",va="top",fontsize=16,bbox={"facecolor":"#243746","edgecolor":"none","boxstyle":"round,pad=.6"})
fig.tight_layout(); save(fig,"01-training-loss.png")

fig, ax = plt.subplots(figsize=(19.2, 10.8))
n=64
im=ax.imshow(attention[0,:n,:n],cmap="magma",origin="lower",interpolation="nearest",aspect="auto")
ax.set_title("Final Block · Attention Head 1 · Validation Context",fontsize=26,pad=18)
ax.set_xlabel("Key position (visible context)"); ax.set_ylabel("Query position")
fig.colorbar(im,ax=ax,fraction=.035,pad=.02,label="Attention weight")
ax.text(.98,.04,"Causal mask blocks all future positions",transform=ax.transAxes,ha="right",fontsize=15,color="#ffd166",bbox={"facecolor":"#243746","edgecolor":"none","boxstyle":"round,pad=.5"})
fig.tight_layout(); save(fig,"02-attention-head.png")

fig, ax = plt.subplots(figsize=(19.2, 10.8)); ax.axis("off")
display="".join(gen.splitlines(True)[:20])[:900]
ax.text(.04,.95,"Generated sample from random initialization",fontsize=27,weight="bold",va="top")
ax.text(.04,.87,f"Tiny Shakespeare · character-level · {summary['steps']:,} updates · no pretrained language model",fontsize=15,color="#48c9b0",va="top")
ax.text(.05,.78,display,fontsize=15,family="DejaVu Sans Mono",va="top",linespacing=1.35,color="#e7edf4")
ax.text(.04,.05,"Output is an unconstrained model sample; spelling, grammar, and coherence are not guaranteed.",fontsize=14,color="#f5b041")
fig.tight_layout(); save(fig,"03-generated-text.png")

fig, ax=plt.subplots(figsize=(19.2,10.8)); ax.axis("off")
ax.text(.06,.91,"Custom decoder-only Transformer",fontsize=28,weight="bold",va="top")
blocks=["Character IDs → token + position embeddings","2 × [LayerNorm → causal 4-head self-attention → residual","     LayerNorm → 4× MLP + GELU → residual]","Final LayerNorm → vocabulary logits → next-character loss"]
ax.text(.08,.77,"\n\n".join(blocks),fontsize=21,family="DejaVu Sans Mono",va="top",linespacing=1.4,color="#48c9b0")
ax.text(.08,.22,f"{summary['parameters']:,} tied-weight parameters   |   context 128   |   vocab {summary['vocabulary_size']} chars   |   CPU",fontsize=17,color="#f5b041")
fig.tight_layout(); save(fig,"04-model-architecture.png")

fig, ax=plt.subplots(figsize=(19.2,10.8)); ax.axis("off")
ax.text(.05,.93,"Experiment record",fontsize=28,weight="bold",va="top")
lines=[f"Corpus: {summary['characters']:,} characters · 90/10 chronological split",f"Vocabulary: {summary['vocabulary_size']} characters · Model: {summary['parameters']:,} parameters",f"Training: {summary['steps']:,} steps · batch 32 · AdamW 3e-4 · seed {summary['seed']}",f"Final train loss: {summary['final']['train_loss']:.4f}",f"Final validation loss: {summary['final']['validation_loss']:.4f}",f"Measured wall time: {summary['wall_seconds']:.1f} s · CPU-only run"]
ax.text(.07,.78,"\n\n".join(lines),fontsize=21,va="top",linespacing=1.35,color="#e7edf4")
ax.text(.05,.08,"Small educational language model; these results do not imply general language competence.",fontsize=15,color="#f5b041")
fig.tight_layout(); save(fig,"05-run-summary.png")

captions={"01-training-loss.png":"Training and held-out validation cross-entropy measured during the CPU run.","02-attention-head.png":"Actual final-block attention weights from one validation context; future positions are masked.","03-generated-text.png":"Text sampled from the trained custom model after 800 optimizer steps.","04-model-architecture.png":"Architecture and measured model size for the custom decoder-only Transformer.","05-run-summary.png":"Dataset size, run configuration, final losses, and measured training wall time."}
(SCREEN/"captions.json").write_text(json.dumps(captions,indent=2)+"\n")

for src in sorted(SCREEN.glob("*.png")):
    with Image.open(src) as im:
        im.save(src.with_suffix(".webp"), "WEBP", quality=88, method=6)
        im.resize((480,270),Image.Resampling.LANCZOS).save(THUMBS / f"{src.stem}-thumb.webp","WEBP",quality=82,method=6)
        if src.name.startswith("01-"):
            im.save(MEDIA / "cover.webp", "WEBP", quality=88, method=6)
            im.resize((960,540),Image.Resampling.LANCZOS).save(CHARTS/"training-loss.webp","WEBP",quality=88,method=6)
        elif src.name.startswith("02-"):
            im.resize((960,540),Image.Resampling.LANCZOS).save(CHARTS/"attention-heatmap.webp","WEBP",quality=88,method=6)

# A 15-second animated results replay derived from the recorded metrics and model sample.
with tempfile.TemporaryDirectory(prefix="transformer-frames-") as td:
    td=Path(td)
    steps=np.array([r["step"] for r in rows]); vals=np.array([r["validation_loss"] for r in rows]); train=np.array([r["train_loss"] for r in rows])
    for i in range(150):
        progress=i/149
        fig, (ax1,ax2)=plt.subplots(1,2,figsize=(19.2,10.8),gridspec_kw={"width_ratios":[1.05,.95]})
        upto=max(2,min(len(rows),int(progress*(len(rows)-1))+1))
        ax1.plot(steps[:upto],train[:upto],color="#48c9b0",lw=3,label="Train")
        ax1.plot(steps[:upto],vals[:upto],color="#f5b041",lw=3,label="Validation")
        ax1.set_title("Measured loss during training",fontsize=21); ax1.set_xlabel("Optimizer step"); ax1.set_ylabel("Cross-entropy"); ax1.grid(alpha=.25); ax1.legend(frameon=False)
        ax1.set_xlim(0,summary["steps"]); ax1.set_ylim(0,max(float(vals[0])*1.1,float(vals.max())*1.1))
        ax2.axis("off"); ax2.set_title("Sample generated by this checkpoint",fontsize=21,pad=16)
        chars=max(1,int(progress*len(gen)))
        ax2.text(.02,.98,gen[:chars],transform=ax2.transAxes,va="top",family="DejaVu Sans Mono",fontsize=11,wrap=True,linespacing=1.25)
        fig.suptitle(f"Transformer from scratch · CPU · step {int(progress*summary['steps']):,} / {summary['steps']:,}",fontsize=25)
        fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(td/f"frame-{i:03d}.png",dpi=100); plt.close(fig)
    out=MEDIA/"demo.mp4"
    subprocess.run(["ffmpeg","-y","-hide_banner","-loglevel","error","-framerate","10","-i",str(td/"frame-%03d.png"),"-c:v","libx264","-pix_fmt","yuv420p","-r","30","-movflags","+faststart",str(out)],check=True)
print(json.dumps({"screenshots":len(list(SCREEN.glob("*.png"))),"video":str(MEDIA/"demo.mp4"),"summary":summary},indent=2))

#!/usr/bin/env python3
"""Render portfolio evidence from the saved ACT training log and PushT rollouts."""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "media"
RUN = ROOT / "runs" / "eval-act-100k-cpu-01"
LOG = ROOT / "logs" / "train-act-100k-cpu-resume-01.log"
SEED_RUNS = {
    1000: ROOT / "runs/eval-act-100k-cpu-01",
    **{seed: ROOT / f"runs/eval-act-100k-gpu-seed-{seed}" for seed in (1001, 1002, 1003, 1004)},
}
EVALUATIONS = {
    seed: json.loads((run / "eval_info.json").read_text())
    for seed, run in SEED_RUNS.items()
}
METRICS = EVALUATIONS[1000]
TASK = METRICS["per_task"][0]["metrics"]
OVERVIEW = METRICS["overall"]
MULTI = json.loads((ROOT / "runs/multiseed-evaluation-100k.json").read_text())
EPISODE_ROWS = []
for seed, evaluation in EVALUATIONS.items():
    task = evaluation["per_task"][0]["metrics"]
    for index, success in enumerate(task["successes"]):
        EPISODE_ROWS.append({"seed": seed, "episode": index, "success": bool(success), "max_reward": task["max_rewards"][index], "sum_reward": task["sum_rewards"][index]})
VIDEOS = RUN / "videos" / "pusht_0"
OUT = MEDIA / "screenshots"
THUMBS = MEDIA / "thumbnails"
CHARTS = MEDIA / "charts"
for folder in (OUT, THUMBS, CHARTS):
    folder.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0b1220", "axes.facecolor": "#111c2e",
    "axes.edgecolor": "#31415c", "axes.labelcolor": "#dce6f4",
    "xtick.color": "#b8c6d9", "ytick.color": "#b8c6d9",
    "text.color": "#eff5ff", "grid.color": "#27364d",
    "font.family": "DejaVu Sans",
})

def save_fig(name: str, fig):
    path = OUT / name
    fig.savefig(path, dpi=100, facecolor=fig.get_facecolor(), bbox_inches=None)
    plt.close(fig)
    return path

def add_footer(fig, text):
    fig.text(.04, .035, text, fontsize=11, color="#90a4bf")

def frame_at(ep: int, fraction: float) -> np.ndarray:
    path = VIDEOS / f"eval_episode_{ep}.mp4"
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(n - 1, int((n - 1) * fraction))))
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not decode {path} at {fraction}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

def draw_frame(ax, image, title):
    ax.imshow(image)
    ax.set_title(title, loc="left", fontsize=13, pad=10, color="#dce6f4")
    ax.axis("off")

def chart_asset(fig, filename):
    p = CHARTS / filename
    fig.savefig(p, dpi=100, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return p

# 01: experiment overview with measured values.
fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
fig.text(.05, .89, "ACT IMITATION LEARNING  /  PUSHT", fontsize=16, color="#69b7ff", weight="bold")
fig.text(.05, .78, "100,000-step checkpoint", fontsize=34, weight="bold")
fig.text(.05, .70, "Action Chunking with Transformers · public demonstrations · simulated planar pushing", fontsize=15, color="#c0cee0")
cards = [
    ("TRAINING", "100,000", "optimizer steps"),
    ("HELD-OUT EVAL", "1 / 40", "successful episodes · 5 seeds"),
    ("MEAN SUM REWARD", f"{MULTI['aggregateMeanSumReward']:.3f}", "40 simulator episodes"),
    ("MEAN MAX REWARD", f"{MULTI['aggregateMeanMaxReward']:.3f}", "40 simulator episodes"),
]
for i, (lab, val, sub) in enumerate(cards):
    x=.05+i*.235
    fig.text(x,.54,lab,fontsize=12,color="#88a0bf",weight="bold")
    fig.text(x,.43,val,fontsize=30,color="#75d6a1" if i==1 else "#eff5ff",weight="bold")
    fig.text(x,.37,sub,fontsize=11,color="#aebed3")
fig.text(.05,.23,"Execution: GMU workstation · 100k checkpoint; final 10k training steps ran on CPU",fontsize=14,color="#dce6f4")
fig.text(.05,.17,"Evaluation: 5 fixed seeds × 8 episodes; seed 1000 on CPU, seeds 1001–1004 on RTX 3090.",fontsize=13,color="#c0cee0")
fig.text(.05,.105,"Only 1 of 40 episodes succeeded. This is weak performance, not a reliability claim; no real robot was used.",fontsize=12,color="#ffcc80")
add_footer(fig,"Source: saved LeRobot evaluation JSON for seeds 1000–1004 and the actual training log")
save_fig("01-run-overview.png",fig)

# 02: selected real rollout frame from the episode marked successful by LeRobot.
fig, ax = plt.subplots(figsize=(19.2,10.8),dpi=100)
fig.subplots_adjust(left=.04,right=.68,top=.88,bottom=.08)
fig.text(.04,.94,"SUCCESSFUL HELD-OUT ROLLOUT",fontsize=18,color="#69b7ff",weight="bold")
draw_frame(ax,frame_at(0,.82),"Episode 0 · final recorded simulator observation")
fig.text(.72,.72,"SUCCESS",fontsize=15,color="#75d6a1",weight="bold")
fig.text(.72,.63,"Episode success\nTrue",fontsize=22,weight="bold")
fig.text(.72,.46,f"Maximum reward\n{TASK['max_rewards'][0]:.3f}",fontsize=18)
fig.text(.72,.31,"Seed 1000 · episode 0\nACT checkpoint: 100,000 steps\nOne success in 40 trials",fontsize=14,color="#c0cee0",linespacing=1.6)
add_footer(fig,"Actual Gymnasium PushT evaluation video frame · no synthetic scene imagery")
save_fig("02-successful-rollout.png",fig)

# 03: time-ordered frames from the same recorded successful episode.
fig, axs = plt.subplots(1,4,figsize=(19.2,10.8),dpi=100)
fig.subplots_adjust(left=.035,right=.98,top=.84,bottom=.11,wspace=.05)
fig.text(.04,.93,"RECORDED POLICY ROLLOUT",fontsize=18,color="#69b7ff",weight="bold")
for ax, t in zip(axs,[0,.32,.65,.98]):
    draw_frame(ax,frame_at(0,t),f"Episode 0 · {t*(int(cv2.VideoCapture(str(VIDEOS/'eval_episode_0.mp4')).get(cv2.CAP_PROP_FRAME_COUNT))-1)/10:.1f} s")
fig.text(.04,.06,"Four observations sampled from the same saved 10 Hz rollout; the full episode is available in the demo video.",fontsize=12,color="#aebed3")
save_fig("03-rollout-timeline.png",fig)

# 04: loss values parsed from actual trainer INFO records.
text = LOG.read_text(errors="replace")
losses=[]
for step, loss in re.findall(r"step:(\d+)K.*?loss:([0-9]+(?:\.[0-9]+)?)", text):
    losses.append((int(step)*1000,float(loss)))
if not losses:
    raise RuntimeError("No training loss records found in actual run log")
xs=np.array([a for a,_ in losses]); ys=np.array([b for _,b in losses])
fig,ax=plt.subplots(figsize=(12,6.75),dpi=160)
ax.plot(xs,ys,color="#65c7ff",linewidth=2,alpha=.7)
unique=np.unique(xs)
means=np.array([ys[xs==s].mean() for s in unique])
ax.plot(unique,means,color="#75d6a1",linewidth=3,marker="o",markersize=5,label="Mean of recorded log entries at each displayed step")
ax.set(title="ACT training loss · recorded trainer log",xlabel="Displayed optimizer step (K)",ylabel="Logged loss")
ax.grid(True,alpha=.25);ax.legend(frameon=False)
chart_asset(fig,"training-loss.png")
fig,ax=plt.subplots(figsize=(19.2,10.8),dpi=100)
ax.plot(xs,ys,color="#65c7ff",linewidth=1.5,alpha=.4)
ax.plot(unique,means,color="#75d6a1",linewidth=3,marker="o",markersize=8)
ax.set_title("TRAINING LOSS  /  FINAL CONTINUATION",loc="left",fontsize=18,color="#69b7ff",pad=22)
ax.set_xlabel("Displayed optimizer step (K)");ax.set_ylabel("Logged loss")
ax.grid(True,alpha=.28)
fig.text(.04,.04,"Values parsed from the actual LeRobot training log. This excerpt covers the final continuation; it is not a full 100k-step curve.",fontsize=12,color="#aebed3")
save_fig("04-training-loss.png",fig)

# 05: per-seed held-out success rates across 40 episodes.
old=json.loads((ROOT/"runs"/"eval-act-90000-01"/"eval_info.json").read_text())["overall"]
fig,ax=plt.subplots(figsize=(19.2,10.8),dpi=100)
seeds=list(EVALUATIONS);rates=[sum(bool(v) for v in EVALUATIONS[s]["per_task"][0]["metrics"]["successes"])/8*100 for s in seeds]
bars=ax.bar([str(s) for s in seeds],rates,color=["#75d6a1" if x else "#74849b" for x in rates],width=.6)
for bar,v in zip(bars,rates):ax.text(bar.get_x()+bar.get_width()/2,v+1.0,f"{v/12.5:.0f}/8",ha="center",fontsize=13,color="#eff5ff",weight="bold")
ax.set_ylim(0,22);ax.set_ylabel("Success rate (%)");ax.set_xlabel("Evaluation seed (8 episodes each)");ax.set_title("HELD-OUT PUSH-T EVALUATION · 40 EPISODES",loc="left",fontsize=18,color="#69b7ff",pad=22)
ax.grid(axis="y",alpha=.25)
fig.text(.04,.04,"Only seed 1000 produced one success; seeds 1001–1004 each scored 0/8. Pooled result: 1/40 (2.5%).",fontsize=12,color="#aebed3")
save_fig("05-heldout-evaluation.png",fig)

fig,axs=plt.subplots(1,5,figsize=(19.2,10.8),dpi=100,sharey=True)
fig.subplots_adjust(left=.05,right=.99,top=.83,bottom=.17,wspace=.12)
fig.text(.04,.93,"PER-EPISODE MAXIMUM REWARD · ALL 40 EVALUATIONS",fontsize=18,color="#69b7ff",weight="bold")
for ax,seed in zip(axs,seeds):
    rows=[r for r in EPISODE_ROWS if r['seed']==seed]
    ax.bar(range(8),[r['max_reward'] for r in rows],color=["#75d6a1" if r['success'] else "#74849b" for r in rows],width=.72)
    ax.set_title(f"Seed {seed}\n{sum(r['success'] for r in rows)}/8 success",fontsize=13)
    ax.set_xticks(range(8),[str(i+1) for i in range(8)]);ax.set_ylim(0,1.12);ax.grid(axis="y",alpha=.25)
    ax.set_xlabel("Episode")
axs[0].set_ylabel("Maximum normalized reward")
fig.text(.04,.06,"Green indicates the evaluator marked that episode successful; all other outcomes are shown without filtering.",fontsize=12,color="#aebed3")
save_fig("06-episode-outcomes.png",fig)

# Export web formats and 16:9 thumbnails for every portfolio screenshot.
for path in sorted(OUT.glob("*.png")):
    im=Image.open(path).convert("RGB")
    im.save(path.with_suffix(".webp"),"WEBP",quality=88,method=6)
    thumb=im.copy(); thumb.thumbnail((480,270),Image.Resampling.LANCZOS)
    canvas=Image.new("RGB",(480,270),"#0b1220")
    canvas.paste(thumb,((480-thumb.width)//2,(270-thumb.height)//2))
    canvas.save(THUMBS/(path.stem+".webp"),"WEBP",quality=82,method=6)
Image.open(OUT/"01-run-overview.webp").save(MEDIA/"cover.webp","WEBP",quality=90,method=6)
print(f"created {len(list(OUT.glob('*.png')))} screenshots; parsed {len(losses)} loss log entries")

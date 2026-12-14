#!/usr/bin/env python3
"""Build sanitized metrics and the relative-path web asset manifest."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web-assets"
PROJECT = json.loads((ROOT / "project.json").read_text())
EVAL = ROOT / "runs/eval-act-100k-cpu-01/eval_info.json"
BASELINE = ROOT / "runs/eval-act-90000-01/eval_info.json"
LOG = ROOT / "logs/train-act-100k-cpu-resume-01.log"
RUN = json.loads(EVAL.read_text())
base = json.loads(BASELINE.read_text())
MULTI = json.loads((ROOT / "runs/multiseed-evaluation-100k.json").read_text())
task = RUN["per_task"][0]["metrics"]
overall = RUN["overall"]
losses = []
for step, loss in re.findall(r"step:(\d+)K.*?loss:([0-9]+(?:\.[0-9]+)?)", LOG.read_text(errors="replace")):
    losses.append({"displayed_optimizer_step": int(step) * 1000, "loss": float(loss)})
metrics = {
    "projectId": PROJECT["id"], "algorithm": "Action Chunking with Transformers (ACT) behavioral cloning",
    "dataset": {"name": "lerobot/pusht", "version": "v3.0", "commit": "b1c3ecbae7f244acc039a3dbc255a00dad1372b9", "episodes": 206, "frames": 25650, "samplingRateHz": 10},
    "training": {"totalOptimizerSteps": 100000, "continuedFromStep": 90000, "continuationSteps": 10000, "continuationDevice": "CPU", "seed": 42, "batchSize": 16, "elapsedForContinuation": "2:20:59", "exitCode": 0, "lossLogRecords": losses},
    "evaluation": {"environment": "Gymnasium PushT-v0", "checkpointStep": 100000, "seeds": [1000, 1001, 1002, 1003, 1004], "devices": ["CPU", "NVIDIA GeForce RTX 3090"], "episodes": MULTI["episodeCount"], "successes": MULTI["aggregateSuccesses"], "successRatePercent": MULTI["aggregateSuccessRatePercent"], "meanSumReward": MULTI["aggregateMeanSumReward"], "meanMaxReward": MULTI["aggregateMeanMaxReward"], "totalElapsedSeconds": sum(x["evaluationSeconds"] for x in MULTI["evaluations"]), "perSeed": MULTI["evaluations"], "seed1000EpisodeDetails": {"successPerEpisode": task["successes"], "maxRewardPerEpisode": task["max_rewards"], "sumRewardPerEpisode": task["sum_rewards"]}},
    "comparison90k": {"checkpointStep": 90000, "seed": 1000, "episodes": base["overall"]["n_episodes"], "successes": int(round(base["overall"]["pc_success"] * base["overall"]["n_episodes"] / 100)), "successRatePercent": base["overall"]["pc_success"], "meanSumReward": base["overall"]["avg_sum_reward"], "meanMaxReward": base["overall"]["avg_max_reward"]},
    "interpretation": "One success was observed in eight fixed-seed episodes. This is insufficient to claim reliable task performance. Training is offline behavior cloning, not reinforcement learning."
}
(ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

def copy(src: Path, rel: str):
    dst = WEB / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

for p in sorted((ROOT / "media/screenshots").glob("*.png")):
    copy(p, "screenshots/" + p.name)
    copy(p.with_suffix(".webp"), "screenshots/" + p.with_suffix(".webp").name)
for p in sorted((ROOT / "media/thumbnails").glob("*.webp")):
    copy(p, "screenshots/thumbnails/" + p.name)
for p in sorted((ROOT / "media/charts").glob("*")):
    if p.is_file(): copy(p, "charts/" + p.name)
copy(ROOT / "media/cover.webp", "cover.webp")
copy(ROOT / "media/demo-100k-eval-40episodes-v2.mp4", "videos/demo-100k-eval-40episodes-v2.mp4")
copy(ROOT / "metrics.json", "metrics/project-metrics.json")
copy(EVAL, "metrics/heldout-evaluation.json")
copy(ROOT / "runs/multiseed-evaluation-100k.json", "metrics/multiseed-evaluation-100k.json")
copy(ROOT / "project.json", "metadata/project.json")
copy(ROOT / "README.md", "metadata/README.md")
copy(ROOT / "technical-notes.md", "metadata/technical-notes.md")
copy(ROOT / "reproduction.md", "metadata/reproduction.md")
copy(ROOT / "sources.md", "metadata/sources.md")

files=[]
for f in sorted(x for x in WEB.rglob("*") if x.is_file() and x.name != "asset-manifest.json"):
    rel=f.relative_to(WEB).as_posix()
    h=hashlib.sha256(f.read_bytes()).hexdigest()
    suffix=f.suffix.lower().lstrip(".") or "file"
    if rel.startswith("screenshots/"): purpose="Actual-run visualization or its web-optimized copy"
    elif rel.startswith("charts/"): purpose="Chart from actual ACT training or held-out evaluation metrics"
    elif rel.startswith("videos/"): purpose="H.264 re-encoding of a saved Gymnasium PushT evaluation rollout"
    elif rel.startswith("metrics/"): purpose="Structured metrics from the real training/evaluation run"
    else: purpose="Project cover or documentation metadata"
    files.append({"path":rel,"type":suffix,"purpose":purpose,"size_bytes":f.stat().st_size,"sha256":h,"coordinate_frame":None,"units":None,"sampling_rate_hz":10 if "video" in rel else None,"joint_names":None,"joint_order":None,"rotation_representation":None,"source":"LeRobot ACT run logs and saved Gymnasium PushT evaluation; see sources.md","license":"See metadata/sources.md","execution_mode":"Open-source Reproduction; Fine-tuning; Simulation; Public Dataset Replay","verified":True})
manifest={"projectName":PROJECT["title"],"projectId":PROJECT["id"],"category":PROJECT["category"],"status":PROJECT["status"],"executionMode":PROJECT["executionMode"],"execution":{"trainingDeviceFinalContinuation":"CPU","evaluationDevice":"CPU","trainingSteps":100000,"evaluationSeed":1000,"evaluationEpisodes":8},"source":"See sources.md and metadata/sources.md","license":PROJECT["license"],"verified":True,"coordinateFrame":"PushT simulator image/pixel coordinates for visuals; no robot world-frame trajectory exported","units":"Reward is normalized by the PushT evaluator; time in seconds","samplingRateHz":10,"jointNames":[],"jointOrder":[],"rotationRepresentation":None,"knownLimitations":PROJECT["limitations"],"files":files}
(WEB / "asset-manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps({"metrics":str(ROOT/"metrics.json"),"webFiles":len(files),"manifest":str(WEB/"asset-manifest.json")},indent=2))

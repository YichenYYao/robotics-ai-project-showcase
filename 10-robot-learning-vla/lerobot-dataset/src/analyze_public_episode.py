#!/usr/bin/env python3
"""Analyze one real LeRobot PushT expert episode and build portfolio visuals."""
from __future__ import annotations

import csv
import json
import os
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EPISODE = ROOT / "results/public-expert-episode-001"
MEDIA = ROOT / "media"
rows = list(csv.DictReader((EPISODE / "trajectory.csv").open()))
meta = json.loads((EPISODE / "metadata.json").read_text())
time = np.asarray([float(r["timestamp_s"]) for r in rows])
agent = np.asarray([[float(r["agent_x_environment_units"]), float(r["agent_y_environment_units"])] for r in rows])
action = np.asarray([[float(r["action_x_environment_units"]), float(r["action_y_environment_units"])] for r in rows])
reward = np.asarray([float(r["reward"]) for r in rows])
success = np.asarray([r["success"].lower() == "true" for r in rows])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16, "axes.titlesize": 22})
NAVY, BLUE, ORANGE, GREEN = "#111827", "#38bdf8", "#fb923c", "#34d399"

def frame(title: str, subtitle: str):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=NAVY)
    fig.text(.055, .93, title, color="white", fontsize=32, weight="bold")
    fig.text(.055, .885, subtitle, color="#cbd5e1", fontsize=16)
    return fig

def panel(ax):
    ax.set_facecolor("#1f2937")
    ax.tick_params(colors="#d1d5db")
    for s in ax.spines.values(): s.set_color("#64748b")
    ax.grid(color="#475569", alpha=.5)
    ax.xaxis.label.set_color("#e2e8f0"); ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("white")

def save(fig, name: str):
    png = MEDIA / "screenshots" / name
    fig.savefig(png, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    image = Image.open(png).convert("RGB")
    image.save(png.with_suffix(".webp"), "WEBP", quality=88, method=6)
    image.resize((480, 270), Image.Resampling.LANCZOS).save(MEDIA / "thumbnails" / png.with_suffix(".webp").name, "WEBP", quality=82)

# Actual observation snapshots are directly copied from dataset episode 0.
fig = frame("LeRobot PushT | Public Expert Demonstration", "Episode 0 • source observations at 0.0 s, 8.0 s and 16.0 s • 10 Hz")
for i, (idx, label) in enumerate(((0, "Start"), (80, "Midpoint"), (160, "Final observation"))):
    ax = fig.add_axes([.055 + i*.305, .17, .28, .62])
    ax.imshow(Image.open(EPISODE / f"frame-{idx:04d}.png")); ax.axis("off")
    ax.set_title(label, color="white", pad=12)
fig.text(.055, .075, "Public dataset replay. This episode's terminal success flag is false; no real robot data is represented.", color="#fbbf24", fontsize=15)
save(fig, "01-observation-sequence.png")

fig = frame("Demonstrated State and Action Path", "Raw PushT environment coordinates • pixel-like units (0–512), not meters")
ax = fig.add_axes([.08, .15, .82, .68]); panel(ax)
ax.plot(agent[:,0], agent[:,1], color=BLUE, lw=3, label="Observed agent point")
ax.plot(action[:,0], action[:,1], color=ORANGE, lw=2, alpha=.9, label="Demonstrated control point")
ax.scatter(*agent[0], color=GREEN, s=130, label="Start")
ax.scatter(*agent[-1], color="#f87171", s=130, marker="X", label="End")
ax.set(xlabel="x (native environment units)", ylabel="y (native environment units)", title="Episode 0 state/action trace")
ax.invert_yaxis(); ax.legend(facecolor="#1f2937", labelcolor="white", loc="best")
fig.savefig(MEDIA / "charts" / "state-action-trajectory.png", dpi=100, facecolor=fig.get_facecolor())
save(fig, "02-state-action-trajectory.png")

fig = frame("State and Action Over Time", "Source dataset timestamps at 10 Hz • state is observed agent point, action is control target")
for j, coord in enumerate(("x", "y")):
    ax = fig.add_axes([.09, .54-j*.38, .82, .25]); panel(ax)
    ax.plot(time, agent[:,j], color=BLUE, lw=2.5, label=f"state {coord}")
    ax.plot(time, action[:,j], color=ORANGE, lw=2, label=f"action {coord}")
    ax.set_ylabel(f"{coord} (native units)"); ax.legend(facecolor="#1f2937", labelcolor="white", ncol=2, loc="upper right")
    if j == 0: ax.set_title("Behavior-cloning demonstration signal")
    if j == 1: ax.set_xlabel("Time (s)")
fig.savefig(MEDIA / "charts" / "state-action-timeseries.png", dpi=100, facecolor=fig.get_facecolor())
save(fig, "03-state-action-timeseries.png")

fig = frame("Reward and Episode Outcome", "Per-frame reward is the dataset's next.reward field; terminal flag is read from episode metadata")
ax = fig.add_axes([.09, .20, .82, .62]); panel(ax)
ax.plot(time, reward, color=GREEN, lw=2.5, label="next.reward")
ax.fill_between(time, 0, reward, color=GREEN, alpha=.16)
ax.set(xlabel="Time (s)", ylabel="Reward", title=f"{len(rows)} frames • {meta['fps']} Hz • terminal success = {bool(success[-1])}")
ax.legend(facecolor="#1f2937", labelcolor="white")
save(fig, "04-reward-and-outcome.png")

fig = frame("Dataset Schema and Provenance", "One version-pinned public demonstration exported through the LeRobot dataset API")
ax = fig.add_axes([.07, .16, .86, .66]); ax.axis("off")
schema = [
    ("Source", "lerobot/pusht • v3.0 • commit " + meta["commit"][:12]),
    ("License", "MIT (dataset card)"),
    ("Episode", f"index {meta['episode_index']} • {len(rows)} frames • {meta['fps']} Hz • terminal success: {bool(success[-1])}"),
    ("Observation", "observation.state → agent x/y in native environment units"),
    ("Action", "action → control-point x/y in native environment units"),
    ("Not present", "No robot joint angles, camera hardware, or physical-robot telemetry in this PushT sample"),
]
for i, (k,v) in enumerate(schema):
    y=.88-i*.145
    ax.text(.02,y,k.upper(),color=BLUE,fontsize=14,weight="bold",transform=ax.transAxes)
    ax.text(.25,y,v,color="white",fontsize=16,transform=ax.transAxes)
fig.text(.055, .075, "This is public simulation data replay and analysis, not a self-collected teleoperation dataset.", color="#fbbf24", fontsize=15)
save(fig, "05-schema-and-provenance.png")

metrics = {
    "projectId": "lerobot-dataset", "dataset": meta, "episodeCount": 1,
    "frameCount": len(rows), "samplingRateHz": int(meta["fps"]),
    "durationSeconds": float(time[-1] - time[0]), "terminalSuccess": bool(success[-1]),
    "meanReward": float(reward.mean()), "minReward": float(reward.min()), "maxReward": float(reward.max()),
    "agentPathLengthNativeUnits": float(np.linalg.norm(np.diff(agent, axis=0), axis=1).sum()),
    "coordinateFrame": meta["coordinate_frame"], "units": meta["units"],
    "execution": {"location": os.environ.get("PORTFOLIO_EXECUTION_LOCATION", "local Linux workstation"), "mode": "CPU data parsing and visualization", "python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "matplotlib": matplotlib.__version__},
    "limitations": ["Single public demonstration episode", "PushT state/action sample has no robot joint states", "No hardware teleoperation or robot deployment was performed"]
}
replication_path = ROOT / "runs/gmu-cpu-analysis-01/metrics.json"
if replication_path.is_file():
    replication = json.loads(replication_path.read_text())
    core_keys = ("frameCount", "samplingRateHz", "durationSeconds", "terminalSuccess", "meanReward", "agentPathLengthNativeUnits")
    metrics["workstationReplication"] = {
        "execution": replication["execution"],
        "coreMetricsMatchLocal": all(metrics[k] == replication[k] for k in core_keys),
        "coreMetrics": {k: replication[k] for k in core_keys},
        "note": "The same included episode was re-analyzed on the GMU workstation CPU; this verifies parser consistency, not an independent episode or policy evaluation."
    }
(ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
(ROOT / "logs/analysis-run.json").write_text(json.dumps({"input": "results/public-expert-episode-001/trajectory.csv", "rows_read": len(rows), "outputs": 5, "metrics": "metrics.json", "execution_device": "CPU"}, indent=2) + "\n")
print(json.dumps({"frames": len(rows), "fps": meta["fps"], "terminal_success": bool(success[-1]), "mean_reward": metrics["meanReward"], "duration_s": metrics["durationSeconds"], "screenshots": 5}, indent=2))

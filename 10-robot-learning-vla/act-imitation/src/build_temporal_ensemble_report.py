#!/usr/bin/env python3
"""Summarize paired ACT PushT temporal-ensemble evaluation and render evidence."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [1005, 1006, 1007, 1008, 1009]
OUT = ROOT / "results/act-temporal-ensemble-10seeds"
OUT.mkdir(parents=True, exist_ok=True)

def per_run(train_seed: int, eval_seed: int) -> dict:
    log = ROOT / f"logs/eval-act-te001-train{train_seed}-seed{eval_seed}.exit"
    assert log.is_file() and log.read_text().strip() == "0", f"Run not successful: {log}"
    path = ROOT / f"runs/eval-act-te001-train{train_seed}-seed{eval_seed}/eval_info.json"
    info = json.loads(path.read_text())
    task = info["per_task"][0]["metrics"]
    overall = info["overall"]
    return {
        "evaluationSeed": eval_seed,
        "episodes": int(overall["n_episodes"]),
        "successes": sum(bool(x) for x in task["successes"]),
        "meanCumulativeReward": float(overall["avg_sum_reward"]),
        "meanMaximumCoverageReward": float(overall["avg_max_reward"]),
        "evaluationSeconds": float(overall["eval_s"]),
        "runDirectory": f"runs/eval-act-te001-train{train_seed}-seed{eval_seed}",
        "source": f"logs/eval-act-te001-train{train_seed}-seed{eval_seed}.log",
    }

training = {}
for train_seed in (43, 44):
    rows = [per_run(train_seed, seed) for seed in SEEDS]
    n = sum(x["episodes"] for x in rows)
    succ = sum(x["successes"] for x in rows)
    training[str(train_seed)] = {
        "trainingSeed": train_seed,
        "episodes": n,
        "successes": succ,
        "successRatePercent": 100 * succ / n,
        "meanCumulativeReward": sum(x["meanCumulativeReward"] * x["episodes"] for x in rows) / n,
        "meanMaximumCoverageReward": sum(x["meanMaximumCoverageReward"] * x["episodes"] for x in rows) / n,
        "perEvaluationSeed": rows,
    }

baseline = json.loads((ROOT / "results/act-generalization-10seeds/metrics.json").read_text())
for key, rows in training.items():
    base = baseline["trainingSeeds"][key]
    baseline_by_seed = {x["seed"]: x for x in base["perEvaluationSeed"]}
    for row in rows["perEvaluationSeed"]:
        ref = baseline_by_seed[row["evaluationSeed"]]
        row["withoutTemporalEnsembling"] = {
            "successes": ref["successes"],
            "meanCumulativeReward": ref["meanCumulativeReward"],
            "meanMaximumCoverageReward": ref["meanMaximumCoverageReward"],
        }

doc = {
    "projectId": "act-imitation",
    "experiment": "Paired inference-time ACT temporal ensembling comparison on five new PushT simulator seeds",
    "dataset": "Gymnasium PushT-v0",
    "temporalEnsembling": {"coefficient": 0.01, "nActionSteps": 1},
    "evaluationSeeds": SEEDS,
    "episodesPerSeedAndCheckpoint": 8,
    "device": "CPU",
    "checkpoints": {
        "43": "runs/act-105k-fresh-coloraug-3090-guarded-01/checkpoints/005000/pretrained_model",
        "44": "runs/act-105k-fresh-coloraug-seed44-4060-guarded-02/checkpoints/005000/pretrained_model",
    },
    "trainingSeeds": training,
    "interpretation": "This is inference-time action smoothing, not additional training. On the five new held-out seeds, neither checkpoint completed an episode with temporal ensembling. Compare task success separately from partial reward and maximum coverage; the result does not support a task-success improvement. The baseline uses the matching checkpoint and seeds without temporal ensembling.",
    "rawEvaluationInfo": [f"runs/eval-act-te001-train{t}-seed{s}/eval_info.json" for t in (43, 44) for s in SEEDS],
    "videoVerification": {"checked": False, "method": "OpenCV decode verification pending"},
}
(OUT / "metrics.json").write_text(json.dumps(doc, indent=2) + "\n")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
fig, axs = plt.subplots(1, 3, figsize=(18, 6.6), constrained_layout=True)
colors = {"43": "#276EF1", "44": "#E07A2D"}
x = range(len(SEEDS))
for key, rows in training.items():
    y = [r["withoutTemporalEnsembling"]["meanCumulativeReward"] for r in rows["perEvaluationSeed"]]
    z = [r["meanCumulativeReward"] for r in rows["perEvaluationSeed"]]
    axs[0].plot(x, y, "--o", color=colors[key], alpha=.55, label=f"Seed {key}, baseline")
    axs[0].plot(x, z, "-o", color=colors[key], label=f"Seed {key}, temporal ensemble")
    ycov = [r["withoutTemporalEnsembling"]["meanMaximumCoverageReward"] for r in rows["perEvaluationSeed"]]
    zcov = [r["meanMaximumCoverageReward"] for r in rows["perEvaluationSeed"]]
    axs[1].plot(x, ycov, "--o", color=colors[key], alpha=.55)
    axs[1].plot(x, zcov, "-o", color=colors[key], label=f"Seed {key}")
    value = rows["successes"]
    axs[2].bar(int(key) - 43, value, color=colors[key], width=.35, label=f"Seed {key}")
    axs[2].text(int(key) - 43, .12, f"{value}/40", ha="center", va="bottom", weight="bold", color=colors[key])
axs[0].set_title("Mean cumulative reward")
axs[0].set_ylabel("Reward per episode")
axs[1].set_title("Mean maximum coverage reward")
axs[1].set_ylabel("Normalized coverage reward")
axs[2].set_title("Successful episodes with temporal ensemble")
axs[2].set_ylabel("Successes / 40 episodes")
axs[2].set_xticks([0, 1], ["Train seed 43", "Train seed 44"])
axs[2].set_ylim(0, 5)
for ax in axs[:2]:
    ax.set_xticks(list(x), [str(s) for s in SEEDS])
    ax.set_xlabel("Held-out simulator seed")
    ax.grid(alpha=.25)
axs[2].grid(axis="y", alpha=.25)
axs[0].legend(fontsize=8, ncol=2, loc="best")
axs[1].legend(fontsize=9, loc="best")
fig.suptitle("ACT PushT: Inference-Time Temporal Ensembling (coefficient 0.01)", fontsize=18, weight="bold")
chart = ROOT / "media/charts/act-temporal-ensemble-10seeds.png"
chart.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(chart, dpi=150, facecolor="white")
plt.close(fig)

panel = ROOT / "media/screenshots/10-temporal-ensemble-evaluation.png"
panel.parent.mkdir(parents=True, exist_ok=True)
canvas = Image.new("RGB", (1920, 1080), "white")
from PIL import ImageDraw, ImageFont
draw = ImageDraw.Draw(canvas)
font_root = Path("/usr/share/fonts/truetype/dejavu")
font_bold = ImageFont.truetype(str(font_root / "DejaVuSans-Bold.ttf"), 32)
font_regular = ImageFont.truetype(str(font_root / "DejaVuSans.ttf"), 20)
font_small = ImageFont.truetype(str(font_root / "DejaVuSans.ttf"), 16)
draw.text((960, 42), "ACT PushT · Temporal-Ensembling Evaluation", fill="#111827", font=font_bold, anchor="mt")
draw.text((960, 96), "80 held-out episodes · five new simulator seeds · CPU · coefficient 0.01", fill="#475569", font=font_regular, anchor="mt")
im = Image.open(chart).convert("RGB")
im.thumbnail((1840, 820), Image.Resampling.LANCZOS)
canvas.paste(im, ((1920 - im.width) // 2, 150))
draw.text((960, 1015), "0/40 task successes for both checkpoints. Dashed lines show the same checkpoints without temporal ensembling.", fill="#334155", font=font_small, anchor="mm")
canvas.save(panel, "PNG", optimize=True)

for png, webp, thumb in [
    (chart, ROOT / "media/charts/act-temporal-ensemble-10seeds.webp", ROOT / "media/thumbnails/act-temporal-ensemble-10seeds.webp"),
    (panel, ROOT / "media/screenshots/10-temporal-ensemble-evaluation.webp", ROOT / "media/thumbnails/10-temporal-ensemble-evaluation.webp"),
]:
    im = Image.open(png).convert("RGB")
    im.save(webp, "WEBP", quality=90, method=6)
    im.thumbnail((480, 270))
    im.save(thumb, "WEBP", quality=85, method=6)

print(json.dumps({k: {"successes": v["successes"], "episodes": v["episodes"], "successRatePercent": v["successRatePercent"], "meanCumulativeReward": v["meanCumulativeReward"], "meanMaximumCoverageReward": v["meanMaximumCoverageReward"]} for k, v in training.items()}, indent=2))

#!/usr/bin/env python3
"""Plot measured yaw and stability screens from actual saved calibration trials."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "results/yaw-calibration-summary.json").read_text())
trials = data["trials"]
labels = [t["trial"].replace("offset_scale_", "k=") for t in trials]
delta = np.array([t["turn_yaw_change_rad"] for t in trials])
zmin = np.array([t["minimum_root_z_m"] for t in trials])
roll = np.array([t["maximum_abs_roll_rad"] for t in trials])
colors = ["#55c2ff" if t["meets_both_screens"] else ("#f6b44b" if t["stability_screen_pass"] else "#ee806f") for t in trials]

plt.rcParams.update({
    "figure.facecolor": "#101722", "axes.facecolor": "#101722",
    "savefig.facecolor": "#101722", "text.color": "#e8eef8",
    "axes.labelcolor": "#c5d1e0", "xtick.color": "#c5d1e0",
    "ytick.color": "#c5d1e0", "axes.edgecolor": "#344255",
    "font.size": 13,
})
fig, axes = plt.subplots(1, 2, figsize=(16, 9))
fig.suptitle("Go2 Yaw Calibration — Direction vs. Stability", fontsize=22, weight="bold", y=.97)
ax = axes[0]
bars = ax.bar(labels, delta, color=colors, width=.66)
ax.axhline(0, color="#e8eef8", lw=1, alpha=.65)
ax.set_ylabel("Measured yaw change during turn (rad)")
ax.set_title("Requested yaw-rate sign: +0.38 rad/s")
ax.set_ylim(float(delta.min()) - .06, float(delta.max()) + .10)
ax.grid(axis="y", alpha=.18)
ax.tick_params(axis="x", rotation=18)
for bar, val in zip(bars, delta):
    ax.text(bar.get_x()+bar.get_width()/2, val + .006, f"{val:+.3f}", ha="center", va="bottom", fontsize=11)
ax = axes[1]
x = np.arange(len(labels))
ax.bar(x-.18, zmin, .36, color="#55c2ff", label="Minimum base height (m)")
ax2 = ax.twinx()
ax2.bar(x+.18, roll, .36, color="#f6b44b", label="Maximum |roll| (rad)")
ax.axhline(data["stability_screen"]["minimum_base_z_m_gt"], color="#55c2ff", ls="--", alpha=.8)
ax2.axhline(data["stability_screen"]["maximum_abs_roll_rad_lt"], color="#f6b44b", ls="--", alpha=.8)
ax.set_xticks(x, labels, rotation=18)
ax.set_ylabel("Minimum base height (m)")
ax2.set_ylabel("Maximum absolute roll (rad)")
ax.set_title("Stability screen (dashed = threshold)")
ax.grid(axis="y", alpha=.18)
h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
ax.legend(h1+h2,l1+l2,loc="upper left",frameon=False,fontsize=10)
fig.text(.5,.04,"No trial both tracked the requested positive turn and passed the upright screen. Polarity values at or below -1.2 toppled.",ha="center",color="#c5d1e0",fontsize=11)
fig.tight_layout(rect=(0,.08,1,.92))
out=ROOT/"media/charts/07-yaw-polarity-extended-calibration.png"
out.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(out,dpi=120)
plt.close(fig)
im=Image.open(out).convert("RGB")
im.save(out.with_suffix(".webp"),quality=88,method=6)
thumb=ROOT/"media/thumbnails/06-yaw-polarity-calibration.webp"
thumb.parent.mkdir(parents=True,exist_ok=True)
im.resize((480,270),Image.Resampling.LANCZOS).save(thumb,quality=84,method=6)
print(out)

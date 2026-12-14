#!/usr/bin/env python3
"""Summarize recorded Go2 yaw-polarity trials without changing raw results."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRIALS = {
    "baseline": ("gmu-cpu-01", None),
    "offset_scale_-1": ("yaw-calibration-01", -1.0),
    "offset_scale_-3": ("yaw-calibration-02", -3.0),
    "offset_scale_-2": ("yaw-calibration-03", -2.0),
    "offset_scale_-1.2": ("yaw-polarity-sweep-m12", -1.2),
    "offset_scale_-1.4": ("yaw-polarity-sweep-m14", -1.4),
    "offset_scale_-1.6": ("yaw-polarity-sweep-m16", -1.6),
}

def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi

summary = {
    "project": "Go2 MuJoCo yaw polarity calibration",
    "execution_mode": "CPU MuJoCo simulation; custom joint-space PD controller",
    "coordinate_frame": "MuJoCo world, +X forward, +Y left, +Z up",
    "angle_unit": "rad",
    "turn_direction_match_definition": "sign of unwrapped measured yaw change during turn matches mean commanded yaw-rate sign",
    "stability_screen": {"minimum_base_z_m_gt": 0.20, "maximum_abs_roll_rad_lt": 0.8, "note": "screening thresholds for this short calibration sweep, not a formal safety certification"},
    "trials": [],
}

for trial, (dirname, scale) in TRIALS.items():
    folder = ROOT / "results" / dirname
    metrics = json.loads((folder / "metrics.json").read_text())
    with (folder / "trajectory.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    indices = [i for i, row in enumerate(rows) if row["phase"] == "trot_turn_left"]
    if not indices:
        raise ValueError(f"No turn samples in {folder}")
    yaws = [float(row["yaw_rad"]) for row in rows]
    unwrapped = [yaws[0]]
    for previous, current in zip(yaws, yaws[1:]):
        unwrapped.append(unwrapped[-1] + wrap(current - previous))
    first, last = indices[0], indices[-1]
    delta = unwrapped[last] - unwrapped[first]
    requested = sum(float(rows[i]["target_yaw_rate_rad_s"]) for i in indices) / len(indices)
    z_min = float(metrics["results"]["root_z_range_m"][0])
    roll = metrics["results"]["roll_range_rad"]
    max_abs_roll = max(abs(float(v)) for v in roll)
    direction_match = delta * requested > 0
    stable = z_min > 0.20 and max_abs_roll < 0.8
    summary["trials"].append({
        "trial": trial,
        "source_run": f"results/{dirname}",
        "turn_offset_scale": scale,
        "turn_yaw_change_rad": round(delta, 8),
        "requested_yaw_rate_rad_s": round(requested, 4),
        "turn_direction_match": direction_match,
        "minimum_root_z_m": round(z_min, 8),
        "maximum_abs_roll_rad": round(max_abs_roll, 8),
        "stability_screen_pass": stable,
        "meets_both_screens": direction_match and stable,
    })

output = ROOT / "results" / "yaw-calibration-summary.json"
output.write_text(json.dumps(summary, indent=2) + "\n")
print(output)
print(json.dumps(summary["trials"], indent=2))

#!/usr/bin/env python3
"""Render portfolio panels from a captured CARLA route-planning run."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/route-astar-02"
MEDIA = ROOT / "media"
SHOTS = MEDIA / "screenshots"
CHARTS = MEDIA / "charts"
THUMBS = MEDIA / "thumbnails"
BG, FG, MUTED, BLUE, GREEN, RED = "#101722", "#e8eef8", "#b8c5d6", "#55c2ff", "#70e0a3", "#ee806f"

for folder in (SHOTS, CHARTS, THUMBS):
    folder.mkdir(parents=True, exist_ok=True)
for path in list(SHOTS.glob("*")) + list(CHARTS.glob("*")) + [MEDIA / "captions.json", MEDIA / "cover.webp"]:
    if path.is_file():
        raise FileExistsError(f"Refusing to overwrite existing portfolio media: {path}")

metrics = json.loads((RUN / "metrics.json").read_text())
if not metrics.get("route_reached"):
    raise RuntimeError("Selected showcase run did not reach its goal; refusing to create a success presentation")
with (RUN / "trajectory.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
traj = {k: np.asarray([float(r[k]) for r in rows]) for k in
        ("time_s", "x_m", "y_m", "speed_m_s", "steer", "throttle", "brake", "route_waypoint_index", "distance_to_goal_m")}
with (RUN / "planned-waypoints.csv").open(newline="") as f:
    plan = list(csv.DictReader(f))
px = np.asarray([float(r["x_m"]) for r in plan]); py = np.asarray([float(r["y_m"]) for r in plan])
frames = sorted((RUN / "camera-samples").glob("*.png"))
if len(rows) < 20 or len(plan) < 20 or len(frames) < 4:
    raise RuntimeError("Insufficient actual run data for the portfolio media; expected >=20 states/waypoints and 4 camera frames")

plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "text.color": FG, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": "#344255", "font.size": 13})

def save_fig(fig, name, dest):
    out = dest / name
    fig.savefig(out, dpi=144, bbox_inches=None)
    plt.close(fig)
    im = Image.open(out).convert("RGB")
    im.save(out.with_suffix(".webp"), quality=88, method=6)
    if dest == SHOTS:
        im.resize((480, 270), Image.Resampling.LANCZOS).save(THUMBS / (out.stem + ".webp"), quality=84, method=6)

def header(fig, title, subtitle):
    fig.text(.055, .94, title, fontsize=23, weight="bold", va="top")
    fig.text(.055, .895, subtitle, fontsize=11, color=MUTED, va="top")

captions = []
for i, frame_path in enumerate(frames[:5], 1):
    im = Image.open(frame_path).convert("RGB").resize((1920, 1080), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(im, "RGBA")
    draw.rectangle((0, 1000, 1920, 1080), fill=(16, 23, 34, 225))
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
    draw.text((44, 1018), f"CARLA {metrics['map']} · simulator frame {frame_path.stem}", fill=(232, 238, 248, 255), font=font)
    name = f"0{i}-carla-route-camera-{i:02d}.png"
    out = SHOTS / name
    im.save(out)
    im.save(out.with_suffix(".webp"), quality=88, method=6)
    im.resize((480, 270), Image.Resampling.LANCZOS).save(THUMBS / (out.stem + ".webp"), quality=84, method=6)
    captions.append({"file": name, "caption": f"Actual synchronized RGB output from the CARLA vehicle camera during the planned route; frame sampled from the simulator recording."})

# Planned route versus the measured vehicle path.
fig = plt.figure(figsize=(13.3333333333, 7.5)); header(fig, "A* Planned Route and Vehicle Trace", f"{metrics['map']} · {metrics['planned_route_length_m']:.1f} m planned · {metrics['actual_travel_distance_m']:.1f} m measured")
ax = fig.add_axes([.09, .14, .82, .68]); ax.plot(px, py, color=BLUE, lw=2, label="Planned waypoint route"); ax.plot(traj["x_m"], traj["y_m"], color=GREEN, lw=1.8, label="Measured vehicle trace"); ax.scatter(px[0], py[0], c="#f6b44b", s=70, label="Start"); ax.scatter(px[-1], py[-1], c=RED, s=70, label="Goal")
ax.set_aspect("equal", adjustable="datalim"); ax.set(xlabel="CARLA world X (m)", ylabel="CARLA world Y (m)"); ax.grid(alpha=.18); ax.legend(frameon=False, loc="best")
save_fig(fig, "01-astar-route-vs-vehicle-trace.png", CHARTS)
fig = plt.figure(figsize=(13.3333333333, 7.5)); header(fig, "Route Planning Evidence", "Actual planned waypoint coordinates and measured vehicle positions from the CARLA run")
ax = fig.add_axes([.10, .15, .56, .68]); ax.plot(px, py, color=BLUE, lw=2, label="A* waypoints"); ax.plot(traj["x_m"], traj["y_m"], color=GREEN, lw=1.6, label="Vehicle trace"); ax.scatter([px[0], px[-1]], [py[0], py[-1]], c=["#f6b44b", RED], s=60); ax.set_aspect("equal", adjustable="datalim"); ax.set(xlabel="World X (m)", ylabel="World Y (m)"); ax.grid(alpha=.18); ax.legend(frameon=False)
ax = fig.add_axes([.71, .21, .25, .54]); ax.axis("off"); ax.text(0, 1, "MEASURED RUN", color=BLUE, fontsize=14, weight="bold", va="top"); lines=[f"Route reached: {metrics['route_reached']}",f"Goal distance: {metrics['final_goal_distance_m']:.2f} m",f"Planned: {metrics['planned_route_length_m']:.1f} m",f"Travelled: {metrics['actual_travel_distance_m']:.1f} m",f"Collisions: {metrics['collision_events']}",f"Frames: {metrics['frame_count']} @ 20 Hz"]
ax.text(0, .82, "\n\n".join(lines), color=FG, fontsize=13, family="monospace", va="top", linespacing=1.4)
save_fig(fig, "08-route-planning-result-1920.png", SHOTS)
captions.append({"file": "08-route-planning-result-1920.png", "caption": "Planned path compared with measured vehicle positions; completion, final goal distance, route length, collision count and recorded frame count are read from the real run data."})

# Route progress and longitudinal/lateral control.
fig = plt.figure(figsize=(13.3333333333, 7.5)); header(fig, "Vehicle State and Control Trace", "Synchronized CARLA measurements at 20 Hz")
ax = fig.add_axes([.09, .55, .84, .27]); ax.plot(traj["time_s"], traj["speed_m_s"], color=GREEN, lw=1.7); ax.set(ylabel="Speed (m/s)"); ax.grid(alpha=.18)
ax = fig.add_axes([.09, .17, .84, .27]); ax.plot(traj["time_s"], traj["steer"], color=BLUE, lw=1.3, label="Steer"); ax.plot(traj["time_s"], traj["throttle"], color=GREEN, lw=1.2, label="Throttle"); ax.plot(traj["time_s"], traj["brake"], color=RED, lw=1.2, label="Brake"); ax.set(xlabel="Simulation time (s)", ylabel="Control command"); ax.grid(alpha=.18); ax.legend(frameon=False, ncol=3)
save_fig(fig, "02-state-and-control.png", CHARTS)
fig = plt.figure(figsize=(13.3333333333, 7.5)); header(fig, "Closed-loop Navigation Measurements", "Speed and goal distance sampled from the recorded vehicle trajectory")
ax = fig.add_axes([.10, .18, .80, .62]); ax.plot(traj["time_s"], traj["distance_to_goal_m"], color=BLUE, lw=2, label="Distance to goal"); ax.set(xlabel="Simulation time (s)", ylabel="Distance to goal (m)"); ax.grid(alpha=.18); ax.legend(frameon=False)
save_fig(fig, "09-goal-approach-1920.png", SHOTS)
captions.append({"file": "09-goal-approach-1920.png", "caption": "Goal-distance trace measured from the CARLA vehicle pose to the planned final waypoint."})

(MEDIA / "captions.json").write_text(json.dumps({"screenshots": captions, "charts": [
    {"file": "charts/01-astar-route-vs-vehicle-trace.png", "caption": "A* planned waypoint route and the actual vehicle trajectory, computed from saved coordinates."},
    {"file": "charts/02-state-and-control.png", "caption": "Measured speed, steering, throttle and brake commands at the simulator sample times."}
]}, indent=2) + "\n")
Image.open(SHOTS / "06-route-planning-result.png").convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS).save(MEDIA / "cover.webp", quality=90, method=6)
print(json.dumps({"screenshots": len(captions), "charts": len(list(CHARTS.glob("*.png"))), "videoSource": str(RUN / "camera.mp4")}, indent=2))

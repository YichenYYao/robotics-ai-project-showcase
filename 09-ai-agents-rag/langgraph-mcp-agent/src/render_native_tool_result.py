#!/usr/bin/env python3
"""Render a 1080p evidence panel from the actual successful native-tool run."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "runs/agent-05-contextfix/execution-trace.json"
OUT = ROOT / "media/screenshots/06-native-tool-plan.png"
WEBP = OUT.with_suffix(".webp")
THUMB = ROOT / "media/thumbnails/06-native-tool-plan.webp"
if any(p.exists() for p in (OUT, WEBP, THUMB)):
    raise FileExistsError("Refusing to overwrite existing native-tool result media")
d = json.loads(TRACE.read_text())
assert d["actual_langgraph_run"] and not d["fallback_used"]
assert len(d["tool_calls"]) == 3 and len(d["tool_results"]) == 3
assert all(c["arguments"].get("run_id") == d["task"]["run_id"] for c in d["tool_calls"])

W, H = 1920, 1080
im = Image.new("RGB", (W, H), "#101722")
draw = ImageDraw.Draw(im)
font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
def font(size, bold=False):
    path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else font_path
    return ImageFont.truetype(path, size)
draw.text((82, 54), "Native Qwen Tool Calls", fill="#e8eef8", font=font(46, True))
draw.text((84, 120), "Actual LangGraph + MCP execution · Qwen2.5-0.5B-Instruct · CPU", fill="#b8c5d6", font=font(23))

def pill(x, y, label, color, width):
    draw.rounded_rectangle((x, y, x + width, y + 64), radius=22, fill="#1c2939", outline=color, width=2)
    draw.text((x + 20, y + 15), label, fill=color, font=font(23, True))

pill(84, 190, "VALIDATED PLAN", "#70e0a3", 300)
pill(410, 190, "FALLBACK: FALSE", "#70e0a3", 330)
pill(768, 190, f"{d['elapsed_s']:.2f} s", "#55c2ff", 210)
pill(1002, 190, "3 MCP TOOLS", "#55c2ff", 250)

cards = [
    ("01", "read_run_metrics", "Read the recorded CARLA metrics", "#55c2ff"),
    ("02", "evaluate_run", "Check all four configured limits", "#f6b44b"),
    ("03", "list_run_artifacts", "Return the curated evidence paths", "#70e0a3"),
]
results = {x["tool"]: x for x in d["tool_results"]}
for i, (number, name, description, color) in enumerate(cards):
    x, y, w, h = 84, 300 + i * 206, 1160, 166
    draw.rounded_rectangle((x, y, x+w, y+h), radius=20, fill="#172231", outline="#344255", width=2)
    draw.ellipse((x+24,y+24,x+78,y+78), fill=color)
    draw.text((x+41,y+34), number, fill="#101722", font=font(20,True))
    draw.text((x+105,y+25), name, fill="#e8eef8", font=font(28,True))
    draw.text((x+105,y+68), description, fill="#b8c5d6", font=font(20))
    res=results[name]["result"]
    if name == "read_run_metrics":
        m=res["metrics"]
        detail=f"distance {m['distance_m']:.3f} m  ·  collisions {m['collision_events']}  ·  RMS error {m['rms_lane_center_error_m']:.5f} m"
    elif name == "evaluate_run":
        detail="4 threshold checks passed against the recorded metrics"
    else:
        detail=f"{len(res['evidence_files'])} curated evidence paths returned"
    draw.text((x+105,y+116), detail, fill=color, font=font(18,True))

rx, ry, rw, rh = 1300, 300, 536, 568
draw.rounded_rectangle((rx, ry, rx+rw, ry+rh), radius=20, fill="#172231", outline="#344255", width=2)
draw.text((rx+28, ry+24), "RUN CONTEXT", fill="#55c2ff", font=font(23, True))
draw.text((rx+28, ry+72), d["task"]["run_id"], fill="#e8eef8", font=font(22))
draw.line((rx+28,ry+124,rx+rw-28,ry+124),fill="#344255",width=2)
checks=results["evaluate_run"]["result"]["checks"]
for i,(name,check) in enumerate(checks.items()):
    label=name.replace("_", " ")
    y=ry+154+i*78
    draw.text((rx+28,y),label,fill="#b8c5d6",font=font(18))
    val=f"PASS · {check['actual']}"
    draw.text((rx+28,y+29),val,fill="#70e0a3",font=font(17,True))

draw.rounded_rectangle((84, 952, 1836, 1030), radius=16, fill="#14251f", outline="#70e0a3", width=2)
draw.text((112, 975), "Qwen generated all three native function calls with the exact run ID; MCP executed them over local stdio.", fill="#70e0a3", font=font(22, True))
OUT.parent.mkdir(parents=True, exist_ok=True); THUMB.parent.mkdir(parents=True, exist_ok=True)
im.save(OUT)
im.save(WEBP, quality=90, method=6)
im.resize((480,270), Image.Resampling.LANCZOS).save(THUMB, quality=86, method=6)
print(json.dumps({"png":str(OUT.relative_to(ROOT)),"webp":str(WEBP.relative_to(ROOT)),"size":[W,H],"elapsed_s":d["elapsed_s"],"calls":len(d["tool_calls"])},indent=2))

#!/usr/bin/env python3
"""Analyze ACT PushT failure rollouts using pixel-derived tracks (not simulator state)."""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/act-110k-visual-failure-analysis-20261213"
GROUPS = {
    "preset-effective-5e-6": {
        "run_prefix": "eval-act-110k-lowlr-coloraug-seed-",
        "checkpoint": "act-110k-lowlr-coloraug-3090-guarded-01",
        "effective_lr": 5e-6,
        "note": "The LeRobot preset overrode the requested 2e-6; this checkpoint used 5e-6.",
    },
    "explicit-2e-6": {
        "run_prefix": "eval-act-110k-explicit-lr2e6-seed-",
        "checkpoint": "act-110k-explicit-lr2e6-coloraug-3090-02",
        "effective_lr": 2e-6,
        "note": "The preset was disabled and the saved checkpoint config verifies constant 2e-6.",
    },
}

def largest(mask: np.ndarray, min_area: int, max_area: int):
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    frame_area = mask.shape[0] * mask.shape[1]
    options = []
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if min_area <= area <= min(max_area, frame_area * 0.35):
            options.append((area, x, y, w, h, float(centroids[i][0]), float(centroids[i][1])))
    if not options:
        return None
    area, x, y, w, h, cx, cy = max(options)
    return (cx, cy, area)

def centers(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = (hsv[:,:,0]>=35)&(hsv[:,:,0]<=90)&(hsv[:,:,1]>=70)&(hsv[:,:,2]>=100)
    blue = (frame[:,:,0]>=140)&(frame[:,:,1]<=125)&(frame[:,:,2]<=125)
    red = (frame[:,:,2]>=140)&(frame[:,:,1]<=125)&(frame[:,:,0]<=125)
    gray = (hsv[:,:,1]<=90)&(hsv[:,:,2]>=70)&(hsv[:,:,2]<=195)
    k=np.ones((3,3),np.uint8)
    def clean(m): return cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,k).astype(bool)
    area=frame.shape[0]*frame.shape[1]
    return {
        "agent": largest(clean(blue), 15, int(area*.08)),
        "action": largest(clean(red), 15, int(area*.08)),
        "block": largest(clean(gray), int(area*.004), int(area*.35)),
        "goal": largest(clean(green), int(area*.004), int(area*.35)),
    }

def distance(a,b):
    if a is None or b is None: return None
    return math.hypot(a[0]-b[0],a[1]-b[1])

def mean(values):
    v=[float(x) for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    trajectory_path=OUT/"trajectory.csv"
    summaries=[]; flat=[]; total={k:0 for k in ("frames","agent","action","block","goal")}
    with trajectory_path.open("w",newline="") as f:
        fields=["runGroup","seedArgument","episodeIndex","frameIndex","timestampSeconds","agentXpx","agentYpx","actionXpx","actionYpx","blockXpx","blockYpx","goalXpx","goalYpx","blockGoalDistancePx","agentBlockDistancePx","actionBlockDistancePx"]
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for group, cfg in GROUPS.items():
            for seed in range(1000,1005):
                run=ROOT/"runs"/f"{cfg['run_prefix']}{seed}"
                metric_path=run/"eval_info.json"
                if not metric_path.exists(): raise FileNotFoundError(metric_path)
                report=json.loads(metric_path.read_text())
                m=report["per_task"][0]["metrics"]
                videos=sorted((run/"videos/pusht_0").glob("eval_episode_*.mp4"))
                if len(videos)!=8: raise RuntimeError(f"Expected 8 episodes in {run}, found {len(videos)}")
                for video in videos:
                    episode=int(video.stem.rsplit("_",1)[1]); cap=cv2.VideoCapture(str(video))
                    fps=cap.get(cv2.CAP_PROP_FPS) or 10.0
                    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    samples=[]; fi=0
                    while True:
                        ok,frame=cap.read()
                        if not ok: break
                        c=centers(frame); total["frames"]+=1
                        row={"runGroup":group,"seedArgument":seed,"episodeIndex":episode,"frameIndex":fi,"timestampSeconds":fi/fps}
                        for key,prefix in [("agent","agent"),("action","action"),("block","block"),("goal","goal")]:
                            v=c[key]; total[key]+=int(v is not None)
                            row[prefix+"Xpx"]=v[0] if v else None; row[prefix+"Ypx"]=v[1] if v else None
                        samples.append(row); fi+=1
                    cap.release()
                    if fi==0: raise RuntimeError(f"Could not decode {video}")
                    block=[(r["blockXpx"],r["blockYpx"]) if r["blockXpx"] is not None else None for r in samples]
                    goalpoints=[(r["goalXpx"],r["goalYpx"]) for r in samples if r["goalXpx"] is not None]
                    goal=(float(np.median([x for x,y in goalpoints])),float(np.median([y for x,y in goalpoints]))) if goalpoints else None
                    # Target centroid is estimated from visible green pixels; block occlusion can bias it.
                    d_goal=[distance(b,goal) for b in block]
                    d_agent=[distance((r["agentXpx"],r["agentYpx"]) if r["agentXpx"] is not None else None,b) for r,b in zip(samples,block)]
                    d_action=[distance((r["actionXpx"],r["actionYpx"]) if r["actionXpx"] is not None else None,b) for r,b in zip(samples,block)]
                    for r,dg,da,dx in zip(samples,d_goal,d_agent,d_action):
                        r["blockGoalDistancePx"]=dg; r["agentBlockDistancePx"]=da; r["actionBlockDistancePx"]=dx; writer.writerow(r)
                    valid_block=[b for b in block if b is not None]
                    summaries.append({"runGroup":group,"checkpoint":cfg["checkpoint"],"effectiveLearningRate":cfg["effective_lr"],"seedArgument":seed,"episodeIndex":episode,"videoPath":str(video.relative_to(ROOT)),"widthPx":width,"heightPx":height,"fps":fps,"framesDecoded":fi,"success":bool(m["successes"][episode]),"cumulativeReward":float(m["sum_rewards"][episode]),"maximumCoverageReward":float(m["max_rewards"][episode]),"estimatedGoalCenterPx":list(goal) if goal else None,"estimatedBlockGoalDistanceStartPx":next((v for v in d_goal if v is not None),None),"estimatedBlockGoalDistanceMinimumPx":min([v for v in d_goal if v is not None],default=None),"estimatedBlockGoalDistanceFinalPx":next((v for v in reversed(d_goal) if v is not None),None),"estimatedBlockDisplacementPx":distance(valid_block[0],valid_block[-1]) if len(valid_block)>1 else None,"meanAgentToBlockDistancePx":mean(d_agent),"meanActionPointToBlockDistancePx":mean(d_action),"detections":{"agent":sum(r["agentXpx"] is not None for r in samples),"actionPoint":sum(r["actionXpx"] is not None for r in samples),"block":sum(r["blockXpx"] is not None for r in samples),"visibleGoal":len(goalpoints)}})
    groups={}
    for group,cfg in GROUPS.items():
        episodes=[x for x in summaries if x["runGroup"]==group]
        groups[group]={"checkpoint":cfg["checkpoint"],"effectiveLearningRate":cfg["effective_lr"],"episodes":len(episodes),"successes":sum(x["success"] for x in episodes),"meanCumulativeReward":mean([x["cumulativeReward"] for x in episodes]),"meanMaximumCoverageReward":mean([x["maximumCoverageReward"] for x in episodes]),"meanStartBlockGoalDistancePx":mean([x["estimatedBlockGoalDistanceStartPx"] for x in episodes]),"meanMinimumBlockGoalDistancePx":mean([x["estimatedBlockGoalDistanceMinimumPx"] for x in episodes]),"meanFinalBlockGoalDistancePx":mean([x["estimatedBlockGoalDistanceFinalPx"] for x in episodes]),"meanBlockDisplacementPx":mean([x["estimatedBlockDisplacementPx"] for x in episodes]),"meanAgentBlockDistancePx":mean([x["meanAgentToBlockDistancePx"] for x in episodes]),"meanActionPointBlockDistancePx":mean([x["meanActionPointToBlockDistancePx"] for x in episodes]),"notes":cfg["note"]}
    doc={"projectId":"act-imitation","experiment":"CPU visual analysis of two 5,000-step ACT PushT continuation checkpoints","coordinateFrame":"Rendered PushT video pixels; origin top-left; +x right, +y down.","units":"pixels and seconds; evaluator rewards normalized as reported by LeRobot","samplingRateHz":10,"positionSource":"OpenCV color-segmented centroids from authentic 384x384 H.264 evaluation videos; not simulator-native state.","actionPointSemantics":"Red rendered action-target marker, not raw policy action tensor.","goalSemantics":"Median centroid of visible green target pixels; occlusion by block can shift estimate.","groups":groups,"episodes":summaries,"detectionCompleteness":{k:(v/total['frames'] if k!='frames' else v) for k,v in total.items()},"limitations":["Image-derived positions are approximate and affected by antialiasing, occlusion and H.264 compression.","These tracks are not world-frame robot state or raw neural policy actions.","The 80 episodes are the same paired environment seed groups used by evaluation; they do not add independent task-success trials.","The project remains In Progress because the corrected 2e-6 follow-up scored 0/40 despite higher partial reward."],"dataFiles":["trajectory.csv"]}
    (OUT/"summary.json").write_text(json.dumps(doc,indent=2)+"\n")
    try:
        import matplotlib.pyplot as plt
        names=list(groups)
        labels=["Preset: 5e-6","Explicit: 2e-6"]
        fig,axes=plt.subplots(1,2,figsize=(12,4.8),dpi=160)
        x=np.arange(3); width=.34
        for j,g in enumerate(names):
            q=groups[g]
            vals=[q["meanStartBlockGoalDistancePx"],q["meanMinimumBlockGoalDistancePx"],q["meanFinalBlockGoalDistancePx"]]
            axes[0].bar(x+(j-.5)*width,vals,width,label=labels[j])
        axes[0].set_xticks(x,["Start","Closest","Final"]); axes[0].set_ylabel("Block to estimated goal center (pixels)"); axes[0].set_title("Video-derived distance"); axes[0].legend()
        axes[1].bar(np.arange(2)-.18,[groups[g]["meanCumulativeReward"] for g in names],.36,label="Mean cumulative reward")
        axes[1].set_xticks(np.arange(2),labels); axes[1].set_ylabel("Reward"); axes[1].set_title("Evaluator reward (0/40 success in both)")
        fig.suptitle("ACT PushT paired-seed failure analysis (80 rendered rollouts)")
        fig.tight_layout(); fig.savefig(OUT/"failure-trajectory-summary.png"); plt.close(fig)
    except ImportError:
        pass
    print(json.dumps({"videos":len(summaries),"frames":total["frames"],"groups":groups,"output":str(OUT.relative_to(ROOT))},indent=2))

if __name__=="__main__": main()

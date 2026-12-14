#!/usr/bin/env python3
"""Aggregate the 2026-12-14 held-out ACT CPU eval and audit pinned PushT episode metadata."""
from __future__ import annotations
import csv, json, statistics
from pathlib import Path
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
OUT = RESULTS / "act-seed49-51-unseen-random5seeds-20261214"
DATA_OUT = RESULTS / "pusht-dataset-quality-audit-20261214"
OUT.mkdir(parents=True, exist_ok=True)
DATA_OUT.mkdir(parents=True, exist_ok=True)
rows=[]
for model in (49,51):
    for seed in range(20261214,20261219):
        run_name=f"eval-act-seed{model}-unseen-random-{seed}-5ep-h25-cpu-20261214"
        p=RUNS/run_name/"eval_info.json"
        d=json.loads(p.read_text())
        m=d["per_task"][0]["metrics"]
        for i,(reward,mx,success) in enumerate(zip(m["sum_rewards"],m["max_rewards"],m["successes"])):
            rows.append({"training_checkpoint_seed":model,"environment_seed":seed,"episode_index":i,"action_horizon":25,"device":"CPU","sum_reward":reward,"max_normalized_coverage_reward":mx,"success":bool(success),"eval_info":str(p.relative_to(ROOT))})
with (OUT/"per-episode.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
summary={"experiment":"ACT seed49 vs seed51, unseen random PushT simulator seeds","date":"2026-12-14","dataset":{"repo":"lerobot/pusht","version":"v3.0","commit":"b1c3ecbae7f244acc039a3dbc255a00dad1372b9"},"evaluation":{"device":"CPU","action_horizon":25,"episodes_per_model":25,"environment_seeds":list(range(20261214,20261219)),"total_episodes":50,"source":"LeRobot eval_info.json, per-episode data"},"models":{}}
for model in (49,51):
    rr=[x for x in rows if x["training_checkpoint_seed"]==model]
    succ=sum(x["success"] for x in rr)
    summary["models"][f"seed{model}"]={"episodes":len(rr),"successes":succ,"success_rate_percent":100*succ/len(rr),"mean_sum_reward":statistics.mean(x["sum_reward"] for x in rr),"mean_max_normalized_coverage_reward":statistics.mean(x["max_normalized_coverage_reward"] for x in rr),"successes_by_environment_seed":{str(s):sum(x["success"] for x in rr if x["environment_seed"]==s) for s in range(20261214,20261219)},"eval_info_paths":sorted({x["eval_info"] for x in rr})}
summary["interpretation"]="Success is the environment's terminal coverage event; partial reward/coverage is not counted as task success. These independently seeded rollouts are a small follow-up, not a reliability claim."
(OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")

# Data quality audit from immutable episode metadata. next.reward is normalized by
# the official env's 0.95 coverage threshold and capped at 1; success flags are stored per frame.
cache=ROOT/".cache/huggingface/hub/datasets--lerobot--pusht/snapshots/b1c3ecbae7f244acc039a3dbc255a00dad1372b9/meta/meta/episodes/chunk-000/file-000.parquet"
t=pq.read_table(cache,columns=["episode_index","length","stats/next.reward/max","stats/next.success/max"])
data=[]
for r in t.to_pylist():
    mx=float(r["stats/next.reward/max"][0]); suc=bool(r["stats/next.success/max"][0])
    data.append({"episode_index":int(r["episode_index"]),"length_frames":int(r["length"]),"max_normalized_coverage_reward":mx,"stored_success_flag":suc,"reaches_success_threshold_by_reward":mx>=1.0})
with (DATA_OUT/"per-episode.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
vals=sorted(x["max_normalized_coverage_reward"] for x in data)
def pct(p):
    k=(len(vals)-1)*p; lo=int(k); hi=min(lo+1,len(vals)-1); return vals[lo]+(vals[hi]-vals[lo])*(k-lo)
audit={"source":{"repo":"lerobot/pusht","version":"v3.0","commit":"b1c3ecbae7f244acc039a3dbc255a00dad1372b9","file":"meta/meta/episodes/chunk-000/file-000.parquet"},"environment_definition":{"package":"gym-pusht 0.1.8","source_file":"gym_pusht/envs/pusht.py","success_threshold_coverage":0.95,"reward_definition":"clip(coverage / 0.95, 0, 1)","success_definition":"coverage > 0.95"},"dataset":{"episodes":len(data),"frames":sum(x["length_frames"] for x in data),"stored_episode_success_flags_true":sum(x["stored_success_flag"] for x in data),"episodes_max_reward_at_least_1":sum(x["reaches_success_threshold_by_reward"] for x in data),"max_reward_quantiles":{"min":vals[0],"p25":pct(.25),"median":pct(.5),"p75":pct(.75),"p90":pct(.9),"max":vals[-1]}},"interpretation":"The pinned demonstration metadata contains no frame-level success flag and no episode whose recorded normalized reward reaches 1.0. It is therefore unsuitable to describe these as success-labeled expert demonstrations. This audit does not establish whether the separate policy-training observations/actions are otherwise optimal."}
(DATA_OUT/"summary.json").write_text(json.dumps(audit,indent=2)+"\n")

fig,axs=plt.subplots(1,2,figsize=(12,4.8))
for model,color in [(49,"#3677b8"),(51,"#d17a22")]:
    v=[x["max_normalized_coverage_reward"] for x in rows if x["training_checkpoint_seed"]==model]
    axs[0].boxplot(v,positions=[model-49+1],widths=.5,patch_artist=True,boxprops={"facecolor":color,"alpha":.55})
    axs[1].bar(model-49+1,sum(x["success"] for x in rows if x["training_checkpoint_seed"]==model),color=color,width=.55)
axs[0].axhline(1.0,color="#a12d2d",linestyle="--",label="success threshold")
axs[0].set_xticks([1,2],["Seed 49","Seed 51"]);axs[0].set_ylabel("Maximum normalized coverage reward");axs[0].set_title("50 unseen randomized episodes");axs[0].legend(frameon=False)
axs[1].set_xticks([1,2],["Seed 49","Seed 51"]);axs[1].set_ylabel("Successful episodes / 25");axs[1].set_ylim(0,25);axs[1].set_title("Terminal task success")
fig.suptitle("ACT PushT held-out CPU evaluation (horizon 25)",fontweight="bold");fig.tight_layout();fig.savefig(OUT/"act-seed49-vs51-unseen-random.png",dpi=180,bbox_inches="tight")
plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4.6));ax.hist(vals,bins=20,color="#4f8f83",edgecolor="white");ax.axvline(1,color="#a12d2d",linestyle="--",label="success threshold (normalized reward = 1)");ax.set_xlabel("Per-episode maximum normalized coverage reward");ax.set_ylabel("Episodes");ax.set_title("Pinned PushT demonstrations: reward coverage distribution");ax.legend(frameon=False);fig.tight_layout();fig.savefig(DATA_OUT/"pusht-demo-reward-distribution.png",dpi=180,bbox_inches="tight");plt.close(fig)
print(json.dumps({"act_summary":str(OUT/"summary.json"),"dataset_audit":str(DATA_OUT/"summary.json"),"models":summary["models"],"dataset":audit["dataset"]},indent=2))

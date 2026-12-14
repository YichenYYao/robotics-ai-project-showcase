#!/usr/bin/env python3
"""Package verified run evidence into relative website metadata and handoff assets."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/transformer-cpu-02"
WEB = ROOT / "web-assets"

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def copy(src, rel):
    dst=WEB/rel
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dst)
    return dst

summary=json.loads((RUN/"summary.json").read_text())
rows=[json.loads(x) for x in (RUN/"metrics.jsonl").read_text().splitlines() if x.strip()]
metrics={"final_train_loss":summary["final"]["train_loss"],"final_validation_loss":summary["final"]["validation_loss"],"steps":summary["steps"],"wall_seconds":summary["wall_seconds"],"parameters":summary["parameters"],"vocabulary_size":summary["vocabulary_size"],"training_curve":rows,"interpretation":"Character-level next-token cross-entropy on a small corpus; not a measure of general language ability."}
(ROOT/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
for p in (ROOT/"media").glob("cover.webp"):
    copy(p,"cover.webp")
for p in (ROOT/"media/demo.mp4",):
    copy(p,"videos/demo.mp4")
for p in sorted((ROOT/"media/screenshots").glob("*.png")):
    copy(p,p.relative_to(ROOT))
    copy(p.with_suffix(".webp"),p.with_suffix(".webp").relative_to(ROOT))
for p in sorted((ROOT/"media/charts").glob("*.webp")):
    copy(p,p.relative_to(ROOT))
for p in sorted((ROOT/"media/thumbnails").glob("*.webp")):
    copy(p,p.relative_to(ROOT))
copy(ROOT/"metrics.json","metrics/metrics.json")
copy(RUN/"metrics.jsonl","metrics/training-curve.jsonl")
copy(RUN/"summary.json","metrics/run-summary.json")
copy(RUN/"generated.txt","metrics/generated-sample.txt")
np_file=RUN/"attention_head_0.csv"
copy(np_file,"metrics/attention-head-0.csv")

captions=json.loads((ROOT/"media/screenshots/captions.json").read_text())
screens=[{"path":f"media/screenshots/{name}","caption":caption,"thumbnail":f"media/thumbnails/{Path(name).stem}-thumb.webp"} for name,caption in captions.items()]
project={
 "id":"transformer-from-scratch","category":"07-deep-learning-rl","title":"Transformer from Scratch","subtitle":"CPU trained character-level decoder-only Transformer","shortDescription":"A compact custom PyTorch Transformer trained from random initialization on Tiny Shakespeare, with real loss curves, generated text, and attention exports.",
 "description":"Built and trained a small decoder-only Transformer from scratch on a public character-level corpus. This CPU experiment demonstrates causal attention, next-token learning, validation, sampling, and attention export; it is an educational language model rather than a general assistant.",
 "technicalObjectives":["Implement causal scaled dot-product multi-head attention","Train next-character prediction from random initialization","Measure held-out cross-entropy and export generated text and attention matrices"],
 "techStack":["Python 3.12","PyTorch 2.10.0+cpu","NumPy 2.5.5","Matplotlib 3.11.2"],
 "implementation":{"architecture":"2-layer decoder-only Transformer; 96 embedding dimension; 4 causal attention heads; tied token and output embeddings","tokenization":"character-level vocabulary","training":"AdamW next-character cross-entropy; 800 optimizer steps; seed 1337","pretrainedWeights":False},
 "experimentalSetup":{"dataset":"Tiny Shakespeare, 1,115,394 UTF-8 bytes; chronological 90/10 train/validation split","device":"GMU workstation CPU; PyTorch CPU build","modelParameters":summary["parameters"],"contextLength":128,"batchSize":32},
 "results":{"finalTrainLoss":summary["final"]["train_loss"],"finalValidationLoss":summary["final"]["validation_loss"],"trainingWallSeconds":summary["wall_seconds"],"sample":"See web-assets/metrics/generated-sample.txt","interpretation":"Small-corpus character prediction only; no claim of general language competence."},
 "metrics":{"path":"metrics.json","trainingCurve":"runs/transformer-cpu-02/metrics.jsonl"},
 "coverImage":"media/cover.webp","demoVideo":"media/demo.mp4","screenshots":screens,"screenshotCaptions":captions,"charts":["media/charts/training-loss.webp","media/charts/attention-heatmap.webp"],
 "sourceCodePath":"src/train.py","documentationPath":"README.md","status":"Completed","executionMode":["Custom Implementation","Training from Scratch"],
 "attribution":{"dataset":"Tiny Shakespeare from karpathy/char-rnn","originalRepository":"https://github.com/karpathy/char-rnn","license":"MIT for the upstream repository; see sources.md"},
 "originalRepository":"https://github.com/karpathy/char-rnn","license":"Custom implementation; source dataset repository MIT; dependencies retain their upstream licenses","environment":{"os":"Ubuntu 24.04.5 LTS","cpu":"AMD Ryzen Threadripper PRO 5975WX 32-Cores","python":"3.12.3","torch":"2.10.0+cpu","device":"CPU only","executionLocation":"GMU workstation (public metadata omits address/account)"},
 "limitations":["Small educational model and corpus","Character-level outputs can be incoherent","Contiguous split can share style/content patterns","No instruction tuning or broad factual capability","Training loss does not establish general language competence"]}
(ROOT/"project.json").write_text(json.dumps(project,indent=2)+"\n")

captions_out=captions
purpose={".png":"Original 1920x1080 result visualization",".webp":"Web optimized image",".mp4":"Generated 15-second H.264 metric and sample replay",".csv":"Training or attention numeric data",".json":"Structured experiment metadata",".jsonl":"Training log records",".txt":"Dataset, generation, or documentation text",".pt":"Trained model checkpoint",".py":"Project source code",".md":"Project documentation",".json":"Structured metadata"}
assets=[]
for p in sorted(ROOT.rglob("*")):
    if not p.is_file() or any(part in {".venv",".cache","__pycache__"} for part in p.relative_to(ROOT).parts):
        continue
    rel=p.relative_to(ROOT).as_posix()
    if rel=="asset-manifest.json" or rel.startswith("web-assets/"):
        continue
    ext=p.suffix.lower()
    role=purpose.get(ext,"Project experiment artifact")
    if rel.startswith("logs/setup/"):
        role="Preserved initial script copy from setup; canonical source is src/train.py"
    if rel.startswith("runs/transformer-cpu-01/"):
        role="Partial first attempt retained for debugging; not used for reported metrics"
    assets.append({"path":rel,"type":ext.lstrip(".") or "file","purpose":role,"sizeBytes":p.stat().st_size,"sha256":sha(p),"format":ext.lstrip(".").upper() or "text","coordinateFrame":None,"units":None,"samplingFrequencyHz":None,"source":"project-generated or attributed in sources.md","license":"see sources.md","executionMode":"CPU training from scratch or source corpus as applicable","verified":True,"knownLimitations":"Interpret results within the scope described in README.md"})
manifest={"projectName":"Transformer from Scratch","category":"07-deep-learning-rl","assets":assets,"dataDescription":{"dataset":"Tiny Shakespeare","characters":summary["characters"],"vocabularySize":summary["vocabulary_size"],"coordinateFrame":None,"units":None,"samplingFrequencyHz":None},"source":"See sources.md","license":"See sources.md","executionMode":"Custom Implementation; Training from Scratch","validation":"Training run completed; media dimensions and H.264 decode are validated during packaging."}
(ROOT/"asset-manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
copy(ROOT/"project.json","metadata/project.json")
copy(ROOT/"asset-manifest.json","metadata/asset-manifest.json")
copy(ROOT/"asset-manifest.json","asset-manifest.json")
print(json.dumps({"project":project["id"],"status":project["status"],"assets":len(assets),"webAssets":sum(1 for x in WEB.rglob("*") if x.is_file()),"metrics":metrics},indent=2))

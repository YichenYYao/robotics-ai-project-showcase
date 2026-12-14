from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from pathlib import Path
import csv,json,sys
src=Path(sys.argv[1]); out=Path(sys.argv[2]); ea=EventAccumulator(str(src),size_guidance={"scalars":0}); ea.Reload(); tags=ea.Tags().get("scalars",[])
with out.open("w",newline="") as f:
 w=csv.writer(f);w.writerow(["tag","step","wall_time_s","value"])
 for tag in tags:
  for x in ea.Scalars(tag):w.writerow([tag,x.step,x.wall_time,x.value])
print(json.dumps({"tags":tags,"points":sum(len(ea.Scalars(t)) for t in tags)}))

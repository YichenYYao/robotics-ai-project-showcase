#!/usr/bin/env python3
"""Sample and save asserted PushT states for a new held-out ACT evaluation."""
import copy,json
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]
template=json.loads((p/'configs/base100k-fixed-unseen20-20261213.json').read_text())
seeds=list(range(20261229,20261249));states=[]
for seed in seeds:
 rng=np.random.default_rng(seed)
 states.append([float(rng.integers(50,450)),float(rng.integers(50,450)),float(rng.integers(100,400)),float(rng.integers(100,400)),0.0])
template['experiment']='ACT seed53/seed58 fresh held-out PushT state block; independent seeded position samples; zero angle avoids legacy CoM shift.'
template['states']=states;template['stateSampling']='For each environment seed 20261229..20261248, sample agent x/y uniformly as integers in [50,450), block x/y in [100,400), and set block angle to 0 rad. Both policies use the same 20 stored states, injected and runtime-asserted.';template['stateSeedArguments']=seeds;template['output']='runs/eval-act-seed53-seed58-newheldout20-fixed-h25-cuda4060-20261214-retry02'
out=p/'configs/seed53-seed58-newheldout20-fixedstates-20261214-retry02.json'
if out.exists():raise SystemExit(f'Refusing existing config {out}')
out.write_text(json.dumps(template,indent=2)+'\n')
print(out)
print('states',len(states),'first',states[0],'last',states[-1])

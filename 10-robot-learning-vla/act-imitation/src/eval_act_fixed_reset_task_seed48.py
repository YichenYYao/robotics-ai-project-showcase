#!/usr/bin/env python3
"""Run LeRobot ACT evaluation with asserted sequential PushT reset states."""
from __future__ import annotations
import json, os, runpy
from pathlib import Path
from gym_pusht.envs.pusht import PushTEnv
cfg=json.load(open(os.environ['ACT_FIXED_RESET_CONFIG']))
states=cfg['states']
original_reset=PushTEnv.reset
reset_calls=0

def fixed_reset(self, seed=None, options=None):
    global reset_calls
    options=dict(options or {})
    # LeRobot's PushT evaluator invokes reset twice per recorded episode in this setup.
    # Both calls receive the same selected state; video first-frame checks independently verify pairing.
    state_index=min(reset_calls//2,len(states)-1)
    state=states[state_index]
    options['reset_to_state']=state
    observation,info=original_reset(self,seed=seed,options=options)
    actual=[float(self.agent.position.x),float(self.agent.position.y),float(self.block.position.x),float(self.block.position.y),float(self.block.angle)]
    if max(abs(a-b) for a,b in zip(actual,state))>1e-6:
        raise RuntimeError(f'Fixed reset mismatch at call {reset_calls}: expected {state}, got {actual}')
    print(f'VERIFIED_ACT_FIXED_RESET call={reset_calls} state_index={state_index} state={actual}',flush=True)
    reset_calls+=1
    return observation,info

PushTEnv.reset=fixed_reset
from lerobot.scripts import lerobot_eval
lerobot_eval.main()

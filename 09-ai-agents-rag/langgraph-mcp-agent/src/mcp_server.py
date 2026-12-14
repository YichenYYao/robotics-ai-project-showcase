#!/usr/bin/env python3
"""Read-only MCP tools over one allow-listed, curated CARLA experiment case."""
from __future__ import annotations
import json
from pathlib import Path
from mcp.server.fastmcp import FastMCP

ROOT=Path(__file__).resolve().parents[1]
CASE_DIR=ROOT/'data/case-study'
CASE=json.loads((CASE_DIR/'run.json').read_text())
METRICS=json.loads((CASE_DIR/CASE['metrics_file']).read_text())
mcp=FastMCP('Robotics Portfolio Read-only Audit Tools')

@mcp.tool()
def read_run_metrics(run_id: str) -> dict:
    """Read the actual metric record for the one allow-listed CARLA lane run."""
    if run_id != CASE['run_id']:
        return {'error':'run_id is not in the allow-list'}
    return {'run_id':run_id,'source_project':CASE['source_project'],'metrics':METRICS}

@mcp.tool()
def list_run_artifacts(run_id: str) -> dict:
    """List evidence paths for the allow-listed run; does not open arbitrary files."""
    if run_id != CASE['run_id']:
        return {'error':'run_id is not in the allow-list'}
    return {'run_id':run_id,'evidence_files':CASE['evidence_files'],'source':'curated portfolio manifest'}

@mcp.tool()
def evaluate_run(run_id: str, minimum_distance_m: float, maximum_collision_events: int,
                 maximum_rms_lane_center_error_m: float, maximum_abs_lane_center_error_m: float) -> dict:
    """Compare recorded experiment values to explicit user-supplied acceptance thresholds."""
    if run_id != CASE['run_id']:
        return {'error':'run_id is not in the allow-list'}
    checks={
      'distance_m':{'actual':METRICS['distance_m'],'limit':minimum_distance_m,'operator':'>=','passed':METRICS['distance_m']>=minimum_distance_m},
      'collision_events':{'actual':METRICS['collision_events'],'limit':maximum_collision_events,'operator':'==','passed':METRICS['collision_events']==maximum_collision_events},
      'rms_lane_center_error_m':{'actual':METRICS['rms_lane_center_error_m'],'limit':maximum_rms_lane_center_error_m,'operator':'<=','passed':METRICS['rms_lane_center_error_m']<=maximum_rms_lane_center_error_m},
      'max_abs_lane_center_error_m':{'actual':METRICS['max_abs_lane_center_error_m'],'limit':maximum_abs_lane_center_error_m,'operator':'<=','passed':METRICS['max_abs_lane_center_error_m']<=maximum_abs_lane_center_error_m}}
    return {'run_id':run_id,'checks':checks,'passed':all(x['passed'] for x in checks.values()),'basis':'values read from copied actual metrics.json'}

if __name__=='__main__':
    mcp.run()

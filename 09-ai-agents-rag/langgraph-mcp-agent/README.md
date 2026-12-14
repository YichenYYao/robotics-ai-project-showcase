# LangGraph and MCP Engineering Audit Agent

## Overview

This project runs a local Qwen2.5-0.5B-Instruct planner inside a LangGraph workflow. The planner emits native function calls for a bounded, read-only MCP server over stdio, which audits a recorded CARLA lane-following experiment.

## Technical Objectives

- Build a stateful three-node LangGraph workflow: `plan_tools` → `mcp_tools` → `summarize`.
- Expose three allow-listed MCP tools for reading recorded metrics, checking explicit limits, and listing evidence paths.
- Keep model inference CPU-only and prevent arbitrary path access through the MCP interface.
- Preserve the raw tool trace so the verdict can be audited.

## Technology Stack

Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 4.57.6, LangGraph 1.2.25, MCP Python SDK 1.30.0, Qwen2.5-0.5B-Instruct.

## System Architecture

The planner receives the exact run ID, thresholds and a fixed native function schema. A validator rejects tool names outside the allow-list and rejects any run ID except `carla-gmu-lane-run`. The MCP server reads only the copied metric fixture and curated evidence-path list. The final summary is deterministically formatted from validated tool results. Early runs without the run ID in the planner context fell back; the corrected run is retained separately and completed without fallback.

## Algorithm Explanation

The graph state carries the task, model response, validated calls, tool results, trace and final answer. The planner proposes calls; validation forms a capability boundary before execution. MCP tools return structured results. The evaluator computes four direct comparisons: distance ≥ 47 m, collisions = 0, RMS lane-center error ≤ 0.03 m, and maximum absolute error ≤ 0.05 m.

## Implementation Details

- `src/agent_contextfix.py`: successful CPU-only native Qwen function calling, LangGraph nodes, tool-call validation and grounded result formatting.
- `src/agent.py`, `src/agent_structured.py`: preserved earlier planner variants used for comparison.
- `src/mcp_server.py`: three read-only MCP tools. It does not accept user-selected file paths.
- `configs/audit-task.json`: task and thresholds.
- `data/case-study/`: copied metrics and a curated list of actual CARLA evidence paths.
- `runs/agent-03/`, `runs/agent-04-structured/`, and `runs/agent-05-contextfix/`: actual planner outputs and complete MCP responses from three isolated runs.

The first two planner attempts failed validation and used the constrained fallback. In `agent-05-contextfix`, the model received the exact target ID in both system and user context and emitted all three native function calls with valid arguments. The validator accepted the plan, all three MCP tools executed, and all four CARLA thresholds passed. This is a successful bounded tool-calling demonstration for one fixed case; it is not evidence of general-purpose agent reliability.

## Experimental Setup

Executed on the GMU workstation in a project `.venv`, using four CPU threads and `CUDA_VISIBLE_DEVICES` empty. No GPU was used. The model snapshot revision is recorded in `runs/agent-03/environment.json`. Model weights were cached on the workstation and are not included in the export.

The case study references one 300-frame CARLA 0.9.15 run in `Town10HD_Opt`. Recorded distance was 47.1597 m, collision count 0, RMS lane-center error 0.0148247 m, and maximum absolute error 0.0368450 m. Each met the configured threshold for this run only.

## Results

The successful native-tool run completed in 15.60 seconds on CPU, used no GPU, emitted three valid calls and passed all four explicit checks. Six 1920×1080 PNG panels, WebP versions, thumbnails, two charts and an 18-second H.264 demo are included. The demo is a static results replay assembled from saved trace panels, not a screen recording of the terminal or CARLA simulator. The earlier 15-second fallback demo remains available for comparison.

## Limitations

- Successful planner validation is demonstrated on one fixed CARLA record and prompt; more independent audit cases are needed to estimate reliability.
- One CARLA run is a narrow audit case, not evidence of general navigation reliability.
- The agent performs a bounded audit, not open-ended engineering research or file access.
- The demo replays result panels and does not show live CARLA execution.
- The source CARLA project remains the authority for original scenario assets and full logs.

## Installation

Create a Python 3.12 virtual environment. Install CPU PyTorch from the official CPU wheel index, then install the remaining dependencies listed in `requirements.txt`. Download the public Qwen checkpoint with `huggingface_hub.snapshot_download` and pass the resolved snapshot directory to the agent. The exact tested revisions and package versions are recorded under `runs/agent-03/`.

## Reproduction Instructions

See [reproduction.md](reproduction.md). The source CARLA run does not need to be rerun: its recorded metric file is copied into this project as the audit fixture.

## References and Attribution

- LangGraph: <https://github.com/langchain-ai/langgraph> (MIT).
- MCP Python SDK: <https://github.com/modelcontextprotocol/python-sdk> (MIT).
- Qwen2.5-0.5B-Instruct: <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct> (Apache-2.0).
- Case study: this portfolio’s actual CARLA run in `04-carla/lane-tracking`; see the source project’s attribution and license record.

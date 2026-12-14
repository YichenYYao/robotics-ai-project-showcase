# AI Agents & RAG — Project Report

**Evidence in this category:** 3 project(s), 18 embedded screenshot(s), 3 MP4 demo video(s), plus source code, result data, and reproduction notes. A completed evidence package means the stated experiment and its records are present; it does not imply broad generalization or robust real-world performance.

## Skills demonstrated

Document retrieval and source grounding, citation/answer evaluation, LangGraph orchestration with local MCP tools, and multi-role evidence review with validation and fallback paths.

## Engineering Document RAG

**Execution mode:** Custom Implementation / Pretrained Model Inference.  
**Software / models:** scikit-learn 1.9.1, Transformers 4.57.6, PyTorch 2.10.0, MiniLM-L6 cross-encoder, Qwen2.5-0.5B-Instruct.

### What was run

TF-IDF, SVD, MiniLM reranking and source-indexed extractive answers. Qwen free-form generation is separately evaluated.

### Results

On the newest five-question run, Top-3 evidence hit 5/5, generated-answer match was 3/5, verified model-provided inline citations were 0/5, and the independently displayed first evidence matched 4/5. In a separate source-grounded evaluation, the system returned supporting excerpts for 13/13 answerable questions and correctly abstained on 2/2 out-of-scope questions; separate free-form Qwen generation matched 6/13 and had no verified citations. These are distinct modes and test sets.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `newest_test.top3_evidence_hit` | 5/5 |
| `newest_test.generated_answer_match` | 3/5 |
| `newest_test.verified_inline_citations` | 0/5 |
| `newest_test.first_displayed_evidence_match` | 4/5 |

**Limitations:** The newest five-question test is small; the generated answer/citation path remains weak (3/5 answer matches, 0/5 supported inline citations). Do not conflate source-extractive results with free-form Qwen generation.

### Screenshots

![Evaluation separates source-supported excerpts, abstentions and free-form generation.](engineering-document-rag/runs/gmu-reranker-v6/media/screenshots/07-evaluation.png)

<sub>Evaluation separates source-supported excerpts, abstentions and free-form generation.</sub>

![The corpus and the source-bound answer architecture.](engineering-document-rag/runs/gmu-reranker-v6/media/screenshots/01-ingestion.png)

<sub>The corpus and the source-bound answer architecture.</sub>

### Demo video

[![Open Engineering Document RAG demo video](engineering-document-rag/runs/gmu-reranker-v6/media/screenshots/07-evaluation.png)](engineering-document-rag/runs/gmu-reranker-v6/media/demo.mp4)

[Open or download the MP4 demo](engineering-document-rag/runs/gmu-reranker-v6/media/demo.mp4)

**Project files:** [README](engineering-document-rag/README.md) · [Technical notes](engineering-document-rag/technical-notes.md) · [Source code](engineering-document-rag/src) · [Project metadata](engineering-document-rag/project.json) · [Raw metrics](engineering-document-rag/runs/gmu-reranker-v6/metrics.json).

## LangGraph + MCP Engineering Audit Agent

**Execution mode:** AI-assisted Implementation / Pretrained Model Inference / CPU.  
**Software / models:** Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 4.57.6, LangGraph 1.2.25, MCP Python SDK 1.30.0, Qwen2.5-0.5B-Instruct.

### What was run

Three LangGraph nodes plan_tools → mcp_tools → summarize. The successful native function-call prompt includes the exact run ID and thresholds. Calls are validated against an allow-list before MCP execution; the final measured values come from structured tool results.

### Results

Qwen2.5-0.5B-Instruct generated three valid native function calls to audit a recorded CARLA run; all four checks passed with no fallback.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `threshold_checks.distance_m.passed` | Yes |
| `threshold_checks.collision_events.passed` | Yes |
| `threshold_checks.rms_lane_center_error_m.passed` | Yes |
| `threshold_checks.max_abs_lane_center_error_m.passed` | Yes |
| `scenario.frames` | 300 |
| `measured_metrics.frames` | 300 |
| `measured_metrics.distance_m` | 47.1597 |
| `measured_metrics.rms_lane_center_error_m` | 0.0148 |

**Limitations:** Successful planner selection has been shown on one fixed CARLA record; more independent audit tasks are needed to measure reliability.; The MCP server exposes only three read-only tools over a copied fixture; this is not an unrestricted or open-ended agent.; The demo is a static replay of saved traces and result panels, not a live screen recording.; Model weights are cached on the workstation and are not included.

### Result charts

![LangGraph + MCP Engineering Audit Agent: acceptance results](langgraph-mcp-agent/media/charts/acceptance-results.png)

<sub>acceptance results</sub>

![LangGraph + MCP Engineering Audit Agent: lane error limits](langgraph-mcp-agent/media/charts/lane-error-limits.png)

<sub>lane error limits</sub>

### Screenshots

![Actual CARLA metrics and their threshold checks, read from the MCP tool result.](langgraph-mcp-agent/media/screenshots/03-acceptance-results.png)

<sub>Actual CARLA metrics and their threshold checks, read from the MCP tool result.</sub>

![The two measured lane-center errors are displayed relative to the recorded acceptance limits.](langgraph-mcp-agent/media/screenshots/04-lane-error-limits.png)

<sub>The two measured lane-center errors are displayed relative to the recorded acceptance limits.</sub>

### Demo video

[![Open LangGraph + MCP Engineering Audit Agent demo video](langgraph-mcp-agent/media/screenshots/03-acceptance-results.png)](langgraph-mcp-agent/media/demo-native-tool-calls.mp4)

[Open or download the MP4 demo](langgraph-mcp-agent/media/demo-native-tool-calls.mp4)

**Project files:** [README](langgraph-mcp-agent/README.md) · [Technical notes](langgraph-mcp-agent/technical-notes.md) · [Source code](langgraph-mcp-agent/src) · [Project metadata](langgraph-mcp-agent/project.json) · [Raw metrics](langgraph-mcp-agent/metrics.json).

## Multi-Agent Collaboration for Robotics Evidence Review

**Execution mode:** Custom Implementation; Pretrained Model Inference.  
**Software / models:** Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 4.57.6, LangGraph 1.2.25, Qwen2.5-0.5B-Instruct.

### What was run

A three-node LangGraph workflow reads fixed JSON evidence, computes weighted metrics, invokes three advisory role prompts, validates numeric totals and role text, and applies an explicit rule-based review fallback when the LLM text gate fails.

### Results

Three Qwen role agents review a 40-episode ACT evaluation; a Python gate catches bad reviewer text and preserves a grounded decision.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `meanSumReward` | 41.4408 |
| `meanMaximumReward` | 0.4222 |
| `numericValidationPassed` | Yes |
| `roleTextGatePassed` | No |
| `workflowValidationPassed` | Yes |
| `heldOutEpisodes` | 40 |
| `successes` | 1 |
| `successRatePercent` | 2.5 |

**Limitations:** All three LLM roles share one 0.5B model; prompts do not create independent models.; The reviewer failed text grounding and required a deterministic fallback.; Text gate is task-specific, not a general fact checker.; One fixed evidence-review task does not establish general agent reliability.; Video is a 15-second H.264 evidence montage, not a live agent or simulator recording.

### Result charts

![Multi-Agent Collaboration for Robotics Evidence Review: success by seed](multi-agent-collaboration/media/charts/success-by-seed.png)

<sub>success by seed</sub>

### Screenshots

![Observed ACT success counts by seed from five actual eight-episode evaluations.](multi-agent-collaboration/media/screenshots/02-heldout-evidence.png)

<sub>Observed ACT success counts by seed from five actual eight-episode evaluations.</sub>

![Verbatim Qwen role messages, including the reviewer text error.](multi-agent-collaboration/media/screenshots/03-agent-messages.png)

<sub>Verbatim Qwen role messages, including the reviewer text error.</sub>

### Demo video

[![Open Multi-Agent Collaboration for Robotics Evidence Review demo video](multi-agent-collaboration/media/screenshots/02-heldout-evidence.png)](multi-agent-collaboration/media/demo.mp4)

[Open or download the MP4 demo](multi-agent-collaboration/media/demo.mp4)

**Project files:** [README](multi-agent-collaboration/README.md) · [Technical notes](multi-agent-collaboration/technical-notes.md) · [Source code](multi-agent-collaboration/src) · [Project metadata](multi-agent-collaboration/project.json) · [Raw metrics](multi-agent-collaboration/metrics.json).

---

Results are tied to the stated implementation mode and test scope. Simulation, public-dataset replay, pretrained inference, fine-tuning, and training from scratch are distinct claims; use the project documentation and source records to interpret each one.

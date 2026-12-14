# AI Agents & RAG — Category Report

**Evidence package:** 3 completed project(s), 18 indexed screenshot(s), and 3 representative demo video(s). Completion means the source, results, documentation, and evidence were collected for the stated scope; it does not mean every learned policy achieved robust performance.

## Demonstrated capabilities

Document retrieval and source grounding, citation/answer evaluation, LangGraph orchestration with local MCP tools, and multi-role evidence review with validation and fallback paths.

## Project records

### Engineering Document RAG

- **Execution mode:** Custom Implementation / Pretrained Model Inference.
- **Technologies:** scikit-learn 1.9.1, Transformers 4.57.6, PyTorch 2.10.0, MiniLM-L6 cross-encoder, Qwen2.5-0.5B-Instruct.
- **Implementation:** TF-IDF, SVD, MiniLM reranking and source-indexed extractive answers. Qwen free-form generation is separately evaluated.
- **Measured result:** Source-grounded mode returned supporting excerpts for 13/13 answerable questions and abstained on 2/2 out-of-scope questions. Separate free-form Qwen matched 6/13 answers and emitted zero verified citations.
- **Limitations:** Single corpus and small curated evaluation. The source-extractive mode is verified; free-form model citations remain unresolved.
- **Evidence:** [README](engineering-document-rag/README.md) · [Technical notes](engineering-document-rag/technical-notes.md) · [Source code](engineering-document-rag/src) · [Metadata](engineering-document-rag/project.json) · [Metrics](engineering-document-rag/runs/gmu-reranker-v6/metrics.json) · [Demo video](engineering-document-rag/runs/gmu-reranker-v6/media/demo.mp4) · [Screenshots](engineering-document-rag/runs/gmu-reranker-v6/media/screenshots/).

### LangGraph + MCP Engineering Audit Agent

- **Execution mode:** AI-assisted Implementation / Pretrained Model Inference / CPU.
- **Technologies:** Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 4.57.6, LangGraph 1.2.25, MCP Python SDK 1.30.0, Qwen2.5-0.5B-Instruct.
- **Implementation:** Three LangGraph nodes plan_tools → mcp_tools → summarize. The successful native function-call prompt includes the exact run ID and thresholds. Calls are validated against an allow-list before MCP execution; the final measured values come from structured tool results.
- **Measured result:** Qwen2.5-0.5B-Instruct generated three valid native function calls to audit a recorded CARLA run; all four checks passed with no fallback.
- **Limitations:** Successful planner selection has been shown on one fixed CARLA record; more independent audit tasks are needed to measure reliability.; The MCP server exposes only three read-only tools over a copied fixture; this is not an unrestricted or open-ended agent.; The demo is a static replay of saved traces and result panels, not a live screen recording.; Model weights are cached on the workstation and are not included.
- **Evidence:** [README](langgraph-mcp-agent/README.md) · [Technical notes](langgraph-mcp-agent/technical-notes.md) · [Source code](langgraph-mcp-agent/src) · [Metadata](langgraph-mcp-agent/project.json) · [Metrics](langgraph-mcp-agent/metrics.json) · [Demo video](langgraph-mcp-agent/media/demo-native-tool-calls.mp4) · [Screenshots](langgraph-mcp-agent/media/screenshots/).

### Multi-Agent Collaboration for Robotics Evidence Review

- **Execution mode:** Custom Implementation; Pretrained Model Inference.
- **Technologies:** Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 4.57.6, LangGraph 1.2.25, Qwen2.5-0.5B-Instruct.
- **Implementation:** A three-node LangGraph workflow reads fixed JSON evidence, computes weighted metrics, invokes three advisory role prompts, validates numeric totals and role text, and applies an explicit rule-based review fallback when the LLM text gate fails.
- **Measured result:** Three Qwen role agents review a 40-episode ACT evaluation; a Python gate catches bad reviewer text and preserves a grounded decision.
- **Limitations:** All three LLM roles share one 0.5B model; prompts do not create independent models.; The reviewer failed text grounding and required a deterministic fallback.; Text gate is task-specific, not a general fact checker.; One fixed evidence-review task does not establish general agent reliability.; Video is a 15-second H.264 evidence montage, not a live agent or simulator recording.
- **Evidence:** [README](multi-agent-collaboration/README.md) · [Technical notes](multi-agent-collaboration/technical-notes.md) · [Source code](multi-agent-collaboration/src) · [Metadata](multi-agent-collaboration/project.json) · [Metrics](multi-agent-collaboration/metrics.json) · [Demo video](multi-agent-collaboration/media/demo.mp4) · [Screenshots](multi-agent-collaboration/media/screenshots/).

## Reproduction and interpretation

Use the linked project README and `reproduction.md` for the exact commands and pinned dependencies. The project metadata records execution mode, environment, sources, and licensing notes. Pretrained inference, fine-tuning, open-source reproduction, and custom implementation are labeled separately; do not infer real-hardware validation from simulation results.

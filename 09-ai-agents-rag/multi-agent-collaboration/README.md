# Multi-Agent Collaboration for Robotics Evidence Review

## Overview
Three role prompts—Researcher, Robotics Engineer, and Reviewer—collaborate in a LangGraph workflow to assess the held-out results of a real ACT PushT checkpoint. The canonical run used the cached Qwen2.5-0.5B-Instruct model on CPU. It recomputed evidence for 40 episodes across five seeds, found 1 success (2.5%), and kept the ACT policy marked In Progress. No training or GPU inference ran in this project. The Qwen Reviewer failed the pooled-versus-seed text gate; the system preserved its raw message and applied an explicit rule-based fallback from validated metrics.

## Technical Objectives
- Pass evidence and analysis between distinct researcher, engineering, and reviewer roles.
- Give each stage a bounded local data tool instead of unrestricted filesystem or network access.
- Validate numeric claims deterministically before writing a final status recommendation.

## Technology Stack and Architecture
Python, LangGraph 1.2.25, PyTorch CPU, Transformers 4.57.6, and Qwen2.5-0.5B-Instruct. One loaded model is reused with three separate role prompts; these are not three independently trained models. The LangGraph edges are Researcher → Robotics Engineer → Reviewer. The Python tools read a fixed evidence JSON, compute a weighted per-seed summary, validate totals and aggregate metrics, check role text for required facts, and apply a labeled fallback when the LLM reviewer fails.

## Algorithm and Implementation
`src/run_collaboration.py` loads the version-pinned source metrics, executes each role using greedy local generation, records each message and tool response, and writes the complete trace. The reviewer node runs deterministic checks: seed episode counts, success totals, pooled success rate, weighted rewards, and seed count. Advisory LLM text cannot override a failed numeric check.

## Experimental Setup and Results
The source is the ACT 100k checkpoint evaluation: 5 seeds × 8 episodes, 40 episodes total. One episode succeeded (2.5%); weighted mean sum reward was 41.441 and mean maximum normalized reward was 0.422. All six numeric checks passed. The LLM Reviewer text gate failed because it omitted the required status and success rate; the labeled rule-based fallback then produced a grounded final decision to keep the policy In Progress due to sparse success. Four isolated outputs are retained. Runs 1–3 expose text-grounding failures; run 4 preserves the raw reviewer failure, invokes the explicit fallback, and passes the overall workflow gate in `results/agent-collaboration-run-04/workflow.json`.

## Limitations
The same 0.5B model produced all three role messages. Small-model text can be wrong; it is advisory and not used for the numeric decision. The Python checks verify the supplied data, not the correctness of the simulator or training setup. This is a single fixed evidence-review task and does not show general agent reliability. Agent conclusions were not used to change the ACT project status automatically.

## Installation and Reproduction
Use Python 3.12 with the packages in `requirements.txt`; cache the pinned model revision locally. Run `python src/run_collaboration.py --run-id a-new-run-id`. The script uses `local_files_only=True`, explicitly hides CUDA, and refuses an existing run directory. Then run `python src/create_visuals.py` to rebuild the figures from the saved trace. The recorded workstation run reused the existing LangGraph project environment to avoid installing a second PyTorch stack.

## References and Attribution
- Qwen2.5-0.5B-Instruct, revision `7ae557604adf67be50417f59c2c2f167def9a775`, Apache-2.0: [Hugging Face model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- LangGraph, MIT: [GitHub repository](https://github.com/langchain-ai/langgraph).
- Evidence is copied from the included ACT portfolio project run; see `sources.md` for its upstream dataset and code attribution.

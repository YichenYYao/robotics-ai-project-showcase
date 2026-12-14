# Evidence Review: ACT PushT 100k Checkpoint

## Researcher
The pooled result for 40 episodes is that 1 episode succeeded with a weighted mean sum reward of 41.441. The seed 1000 has an average sum reward of 34.961, while the seed 1001 has no successes or rewards.

## Robotics Engineer
Future diagnostic test: Weighted Mean Sum Reward (WMSR) of 41.441.
Untested proposal: Seed Success Rate Percent (SSRP) of 2.5%

## LLM Reviewer output (raw)
One concise sentence stating the findings:

The pooled result shows that 1 out of 40 episodes resulted in a successful outcome with a weighted mean sum reward of 41.441, while the seed 1000 had an average sum reward of 34.961, indicating a low success rate despite having fewer successes compared to other seeds.

## Final review
Rule-based reviewer fallback: Keep In Progress; observed success is too sparse to claim reliable task completion. The pooled result is 1 of 40 episodes (2.5%); this is insufficient evidence of reliable task completion.

## Deterministic validation

- Held-out episodes: 40
- Successes: 1 (2.50%)
- Mean sum reward: 41.441
- Mean maximum normalized reward: 0.422
- Seed successes: {"1000": 1, "1001": 0, "1002": 0, "1003": 0, "1004": 0}
- Numeric checks passed: True
- LLM text gate passed: False
- Rule-based fallback applied: True
- Overall workflow validation passed: True
- Decision: Keep In Progress; observed success is too sparse to claim reliable task completion.

The raw model reviewer output is retained. If it fails this task-specific text gate, the final report uses a clearly labeled rule-based fallback from validated metrics. This guard is not a general language fact-checker. No proposed change was trained or evaluated in this run.

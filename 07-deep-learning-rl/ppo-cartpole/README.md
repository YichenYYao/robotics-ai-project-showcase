# PPO CartPole Policy Evaluation

On 20 paired CartPole-v1 evaluation seeds, mean returns were 446.95 for deterministic PPO and 21.10 for random actions. PPO reached the 500-step limit in 8/20 runs; the random baseline reached it in 0/20.

## Method

Stable-Baselines3 PPO trained on CPU for 30,720 steps with seed 23. Each evaluation policy resets the same 20 seeds (700–719); random actions are seeded independently per episode. The MP4 is a drawn replay of saved Gymnasium rollout states with sampling and comparison cards.

## Limitations

Single training seed, short simulator task, finite evaluation seed set. The random policy is a baseline rather than an alternative trained controller.

## Artifacts

- [Demo](media/demo.mp4)
- [Metrics](metrics.json)
- [Raw result](results/evaluation.json)
- [Reproduction](reproduction.md)
- [Technical notes in Chinese](technical-notes.md)
- [Sources](sources.md)

## Screenshot captions

- [01-initial-state](media/screenshots/01-initial-state.png) · Both policies start from the same simulated state.
- [02-early-control](media/screenshots/02-early-control.png) · The paired rollout shows early control actions.
- [03-baseline-terminated](media/screenshots/03-baseline-terminated.png) · The random policy terminates early in the recorded trial.
- [04-trained-policy-midpoint](media/screenshots/04-trained-policy-midpoint.png) · The trained policy continues balancing in the paired trial.
- [05-final-evaluation](media/screenshots/05-final-evaluation.png) · A summary compares outcomes across the 20 evaluation seeds.
- [06-training-return](media/screenshots/06-training-return.png) · Training monitor returns show the recorded learning history.

# Qwen LoRA for Robot Command Labels

CPU PEFT fine-tuning used 36 examples, 24 optimizer updates and 540,672 trainable parameters. Exact matches on six independent held-out commands improved from 4/6 to 6/6. Both changed predictions were NAVIGATE examples.

## Method

The same cached Qwen checkpoint and held-out commands are evaluated before and after training. The assistant target tokens contribute to the causal language-model loss. The video is an edited slideshow of saved predictions and training loss, with each card held for two seconds.

## Limitations

Only six test examples over three labels. The demonstration measures a small controlled evaluation with no broad generalization claim.

## Artifacts

- [Demo](media/demo.mp4)
- [Metrics](metrics.json)
- [Raw result](results/experiment.json)
- [Reproduction](reproduction.md)
- [Technical notes in Chinese](technical-notes.md)
- [Sources](sources.md)

## Screenshot captions

- [01-exact-match](media/screenshots/01-exact-match.png) · Exact matches rise from four to six on the same held-out set.
- [02-training-loss](media/screenshots/02-training-loss.png) · The logarithmic plot shows all 24 training losses.
- [03-navigate](media/screenshots/03-navigate.png) · Both navigation labels change to the expected label.
- [04-inspect](media/screenshots/04-inspect.png) · The two inspection predictions match in both model configurations.
- [05-stop](media/screenshots/05-stop.png) · The two stop predictions match in both model configurations.

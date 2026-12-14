# Sources and Licenses

- **Dataset:** Tiny Shakespeare plain-text corpus, downloaded from `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`. Dataset curator/repository: [karpathy/char-rnn](https://github.com/karpathy/char-rnn). SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`; size: 1,115,394 bytes. The source is the public-domain works of William Shakespeare. The repository does not attach an explicit standalone license to this text file; attribution is retained because the corpus compilation and text formatting are distributed by that repository.
- **Reference implementation and educational configuration:** [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT), MIT license. No nanoGPT source code was copied into this custom model; the repository documents a character-level Shakespeare training example and points to the dataset source. This project implements its own tokenizer, model, training loop, and evaluation.
- **PyTorch:** [PyTorch](https://github.com/pytorch/pytorch), BSD-3-Clause, version 2.15.0+cpu.
- **NumPy:** [NumPy](https://github.com/numpy/numpy), BSD-3-Clause, version 2.5.5.
- **Media:** plots are generated from the recorded training CSV, tokenizer, attention tensor, generated samples, and metrics. No third-party image or video assets are included.

No external model weights were downloaded or used.

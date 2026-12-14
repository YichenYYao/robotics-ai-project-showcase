# Sources and Licenses

| Resource | Version / identifier | License / attribution | Notes |
| --- | --- | --- | --- |
| Tiny Shakespeare text | `karpathy/char-rnn`, `data/tinyshakespeare/input.txt`, downloaded 2026-12-07 | Repository license MIT; text is a curated subset of Shakespeare plays | SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`; 1,115,394 bytes |
| Custom Transformer implementation | This project `src/train.py` | Original project implementation | Uses PyTorch modules and a manually implemented causal attention operation |
| PyTorch | 2.10.0+cpu | BSD-style license | CPU-only build |
| NumPy | 2.5.5 | BSD-3-Clause | Training metrics and attention export |
| Matplotlib | 3.11.2 | Matplotlib license | Charts and result panels |

Upstream links:

- https://github.com/karpathy/char-rnn (MIT)
- https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
- https://pytorch.org/
- https://github.com/numpy/numpy
- https://github.com/matplotlib/matplotlib

The project did not clone nanoGPT or use its training implementation; nanoGPT's Shakespeare preparation page is cited for educational context only.

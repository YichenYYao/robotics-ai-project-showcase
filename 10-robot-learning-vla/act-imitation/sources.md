# Sources and Licenses

| Resource | Version | License / attribution | Use |
| --- | --- | --- | --- |
| LeRobot | `v0.4.4` | Apache-2.0 | Policy implementation, dataset loader, training and evaluation utilities |
| PushT dataset | `lerobot/pusht`, tag `v3.0`, commit `b1c3ecbae7f244acc039a3dbc255a00dad1372b9` | MIT, as stated in the official dataset card | 206 demonstration episodes, 25,650 frames, 10 Hz |
| ACT paper | Zhao et al., 2023 | Research paper | Action-chunking imitation-learning method reference |
| Visual backbone | torchvision ResNet-18 ImageNet weights | torchvision model weights | Pretrained visual backbone; no full foundation model |
| Gym-PushT | `gym-pusht==0.1.8` | See upstream package metadata | Headless planar pushing evaluation environment |

Upstream links:

- https://github.com/huggingface/lerobot/tree/v0.4.4
- https://huggingface.co/datasets/lerobot/pusht/tree/v3.0
- https://arxiv.org/abs/2304.13705
- https://pypi.org/project/gym-pusht/
- https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html

This project trains an ACT policy with LeRobot tools. It is not a real robot run, and the pretrained ResNet visual backbone is explicitly attributed.


## Local implementation source

gym-pusht 0.1.8 installed source `gym_pusht/envs/pusht.py` (success threshold and normalized coverage reward); package version and source behavior recorded in `results/pusht-dataset-quality-audit-20261214/summary.json`.

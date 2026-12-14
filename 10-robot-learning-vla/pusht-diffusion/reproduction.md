# Reproduction

Run from this project directory with the dependencies recorded in [requirements.txt](requirements.txt). Use an unused output directory.

```bash
hf download lerobot/diffusion_pusht --revision 046fc281b07dcb97b191aaf3d48b457347f3dabe --local-dir .cache/pusht-model
bash src/run.sh .cache/pusht-model runs/reproduction/eval
```

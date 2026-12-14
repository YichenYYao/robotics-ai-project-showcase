# Reproduction

1. Use NVIDIA's supported Isaac Sim 6.2 installation and the Python environment that provides `isaacsim` and Replicator. This run used the Isaac Lab 2.3.2 workstation environment.
2. Check GPU selection with `nvidia-smi`; the captured workstation used an RTX 3090 and GPU index 1 in the Isaac Sim process.
3. Choose a new, empty output directory. The script creates the directory and will raise if it already exists.
4. Run:

```bash
python src/run-pathtrace.py --output results/runs/your-new-run --gpu 1 --count 12 --seed 117
```

5. Verify that the output contains 12 numbered RGB, semantic segmentation, depth and tight-box outputs plus `manifest.json`. Confirm image dimensions and that depth arrays contain finite positive values.
6. Do not overwrite the preserved `results/runs/gmu-04-pathtrace/` evidence. The website demo is a one-capture-per-second replay encoded to H.264 at 12 fps; it is not a continuous real-time recording.

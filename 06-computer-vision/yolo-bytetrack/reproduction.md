# Reproduction

Run from this project directory with the dependencies recorded in [requirements.txt](requirements.txt). Use an unused output directory.

```bash
mkdir -p runs/reproduction
curl -fL https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/vtest.avi -o runs/reproduction/vtest.avi
ffmpeg -i runs/reproduction/vtest.avi -t 22 -c:v libx264 runs/reproduction/input.mp4
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o runs/reproduction/yolo11n.pt
python src/run.py --run runs/reproduction --device 0
```

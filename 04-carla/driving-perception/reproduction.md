# Reproduction

## Environment

The historical run used the GMU workstation's existing CARLA API environment (Python 3.10.22, CARLA 0.9.15) and the project-local YOLO GPU environment that existed under `06-computer-vision/yolo-bytetrack` (Python 3.12.3, PyTorch 2.11.0+cu130, Ultralytics 8.4.227, OpenCV 5.1.0). A project-local `.venv` clone of that pinned inference environment was prepared afterward and CUDA device mapping was verified to resolve to an RTX 3090. The CARLA server and Python client use separate processes. CUDA device visibility was `1` on the host; inference uses logical device `0` inside that visibility mask.

The CARLA release, checkpoint checksum and exact parameters are recorded in `environment.json` and `configs/run.json`. The YOLO11n weights are supplied from the workstation cache, not bundled.

## Run

Start CARLA 0.9.15 on an isolated port, with the 3090 only if it is available:

```bash
cd "$CARLA_ROOT"
CUDA_VISIBLE_DEVICES=1 timeout 900s ./CarlaUE4.sh -carla-server -RenderOffScreen -nosound -quality-level=Low -ResX=1280 -ResY=720 -carla-rpc-port=2288 -carla-streaming-port=2289
```

In a second terminal, capture into a new, unused run folder:

```bash
cd 04-carla/driving-perception
CUDA_VISIBLE_DEVICES=1 timeout 180s "$CARLA_PYTHON" src/capture_carla.py --port 2288 --tm-port 8088 --output runs/carla-perception-new --seconds 12 --fps 20 --traffic 10
```

Then stop only the CARLA server process started for that run. Run detection/ByteTrack on the saved sensor video:

```bash
cd 04-carla/driving-perception
CUDA_VISIBLE_DEVICES=1 YOLO_CONFIG_DIR="$PWD/.config" timeout 240s .venv/bin/python src/run_perception.py \
  --input runs/carla-perception-new/camera.mp4 \
  --model "$YOLO11N_CHECKPOINT" \
  --output runs/carla-perception-new/yolo --device 0
```

Render website visuals after the run metrics and detections exist:

```bash
python src/render_media.py
```

The captured demo is 12 seconds of annotated replay plus a 5-second results card. No frame interpolation or model-training stage is used.

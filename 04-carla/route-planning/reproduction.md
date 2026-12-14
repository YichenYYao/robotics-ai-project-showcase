# Reproduction

1. Install CARLA 0.9.15 and its matching Python API in an isolated project environment.
2. Start the CARLA server with a free RPC port and an available renderer.
3. Activate the environment and run `python src/run_route.py --port 2450 --output runs/route-<unique-id>`.
4. Inspect `metrics.json`, `planned-waypoints.csv`, `trajectory.csv`, and the camera synchronization/frame count.
5. Encode the BGRA stream as H.264 using 960×540 at 20 FPS, then validate frame count and decode.

Do not reuse an existing run directory. The recorded workload does not require training or external datasets.

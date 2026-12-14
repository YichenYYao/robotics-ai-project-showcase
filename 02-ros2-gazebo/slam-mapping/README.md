# TurtleBot3 SLAM Mapping in Gazebo

## Overview
A simulated TurtleBot3 Burger explored an indoor Gazebo scene while ROS 2 Jazzy `slam_toolbox` built and published an occupancy grid. The project records real `/scan`, `/odom`, `/tf`, `/map`, and velocity-command messages, saves map snapshots, and exports a final PGM/YAML map. This is simulation, not real-robot mapping.

## Technical Objectives
- Launch Gazebo Sim with TurtleBot3 and ROS-Gazebo sensor/odometry bridges.
- Run asynchronous scan-matching SLAM using odometry and transform data.
- Record measured movement, LaserScan samples, TF, evolving maps, and map metadata.
- Save a portable occupancy map and produce a reproducible visualization.

## Technology Stack
ROS 2 Jazzy, Gazebo Sim 8.15.0, TurtleBot3 Burger, `ros_gz_sim`, `ros_gz_bridge`, `slam_toolbox`, Nav2 `map_saver_cli`, Python, NumPy, Matplotlib, Pillow and FFmpeg. Mapping uses the CPU. The local Gazebo GUI/sensor renderer uses the host graphics driver; no RTX 5090 was used.

## System Architecture
The project launch wrapper starts Gazebo server and GUI, spawns the Burger, and bridges `/scan`, `/odom`, `/tf`, `/clock`, and `/cmd_vel`. `slam_toolbox` consumes `/scan` and TF to publish `/map` and `map→odom`. `src/slam_capture.py` sends a timed velocity pattern and records topics. `nav2_map_server map_saver_cli` saves PGM/YAML. `src/render_slam_media.py` derives charts, screenshots, and a time-compressed map-growth video from the saved data.

## Algorithm Explanation
`slam_toolbox` runs in asynchronous mapping mode with Ceres scan matching. It relates sequential LaserScan observations using odometry/TF as an initial motion estimate, optimizes scan alignment, updates the map-to-odom transform, and integrates occupancy evidence into a 2-D grid. The map resolution is 0.05 m/cell; configured laser maximum and scan-buffer distance match the TurtleBot3 lidar's 3.5 m range.

## Implementation Details
`configs/mapper.yaml` sets map/odom/base frames, scan topic, update cadence, matching and loop-closure parameters. `src/run_slam.sh` assigns ROS domain 49 by default, starts the server and GUI, checks the sensor and odometry stream with `--no-daemon`, starts SLAM, verifies `/map`, records a 50 s movement pattern and saves the map. The CLI daemon bypass avoids stale graph-discovery state when changing ROS domains.

## Experimental Setup and Results
Local Ubuntu 24.04.5, ROS 2 Jazzy, Gazebo Sim 8.15.0, isolated ROS domain 49, CPU physics. The accepted reference run is `runs/run-11/` (see its `metrics.json` for exact counts and map extents). It collects a 50 s wall-time run, actual odometry and full laser scans, map snapshots, TF samples, a saved occupancy grid and an H.264 time-compressed replay. Screenshots and charts are exported under `media/` from the saved run outputs.

## Limitations
This is a simulated indoor mapping run on one TurtleBot3 world and a scripted route; it does not evaluate localization against ground truth or navigation goal success. One initial scan can be dropped while the TF cache starts. Grid cells are 5 cm and limited by the 3.5 m lidar range. Map and odometry are kept in their documented coordinate frames; they should not be overlaid without applying the recorded `map→odom` transform. The MP4 is a visualization of saved map snapshots and odometry, not a live screen recording.

## Installation
Use the existing ROS 2 Jazzy installation plus TurtleBot3 Gazebo/description, `slam_toolbox`, and Nav2 map server packages. No administrator install is needed if these ROS packages are already present. The project virtual environment reuses Ubuntu scientific Python packages and installs `imageio-ffmpeg` from `requirements.txt`.

## Reproduction Instructions
```bash
source /opt/ros/jazzy/setup.bash
source /path/to/turtlebot3_workspace/install/setup.bash
SLAM_RUN_NAME=run-<new-id> ROS_DOMAIN_ID=49 src/run_slam.sh
```
The runner creates a new output directory under `runs/`; it refuses to reuse a directory with a `.started` marker. After the run:

```bash
.venv/bin/python src/render_slam_media.py --run-dir runs/run-<new-id> --media-dir media/<new-media-id>
```

## References
- `slam_toolbox`: https://github.com/SteveMacenski/slam_toolbox
- TurtleBot3 simulation resources: https://github.com/ROBOTIS-GIT/turtlebot3_simulations
- TurtleBot3 description: https://github.com/ROBOTIS-GIT/turtlebot3
- ROS-Gazebo bridge: https://github.com/gazebosim/ros_gz

## Attribution
TurtleBot3 Burger URDF/meshes and Gazebo assets derive from the official TurtleBot3 ROS packages; package metadata declares Apache-2.0. Gazebo Sim, ROS-Gazebo bridge, slam_toolbox, and Nav2 are upstream open-source projects. The route generator, topic recorder, map media renderer, project documentation, and export metadata are custom portfolio work.

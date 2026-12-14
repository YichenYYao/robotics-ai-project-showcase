# Reproduction

1. Use ROS 2 Jazzy, Gazebo Sim 8, TurtleBot3 Burger description/Gazebo packages, `slam_toolbox`, and Nav2 map server.
2. Source `/opt/ros/jazzy/setup.bash` and the TurtleBot3 workspace overlay.
3. Launch a new experiment: `SLAM_RUN_NAME=run-<new-id> ROS_DOMAIN_ID=49 src/run_slam.sh`. The script records logs and outputs under `runs/<new-id>/`.
4. It validates LaserScan and odometry with `ros2 topic echo --no-daemon`, starts online async SLAM, sends a scripted 50 s velocity sequence, records map/TF/scan/odom, and saves the PGM/YAML map.
5. Render media from the output: `.venv/bin/python src/render_slam_media.py --run-dir runs/<new-id> --media-dir media/<new-media-id>`.
6. Compare `results/metrics.json`, actual occupancy counts, `odometry.csv`, `laser_scans.json`, `tf_samples.json`, and `saved-map.yaml`.

The reference mapping run uses Ubuntu 24.04.5, ROS 2 Jazzy, Gazebo 8.15.0, TurtleBot3 Burger, slam_toolbox and CPU physics. No 5090 is required.

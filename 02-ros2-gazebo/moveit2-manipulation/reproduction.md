# Reproduction

1. Use ROS 2 Jazzy and MoveIt Panda resources (package version 3.1.0); no GPU is required.
2. Create `.venv` with `python3 -m venv --system-site-packages .venv`, then install `requirements.txt`.
3. Terminal 1: source `/opt/ros/jazzy/setup.bash`, set `ROS_DOMAIN_ID=48 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, launch `ros2 launch moveit_resources_panda_moveit_config demo.launch.py`.
4. Terminal 2: run `python3 src/send_pose_goal.py --out runs/<new-run>/results --x 0.42 --y 0.18 --z 0.42`.
5. Render with `.venv/bin/python src/render_trajectory.py --run-dir runs/<new-run> --media-dir media/<new-media-run>`.
6. Inspect the action result, controller log and FK target error. Use new paths so the baseline is preserved.

Reference setup: Ubuntu 24.04.5, ROS 2 Jazzy, MoveIt Panda resources 3.1.0, CPU mock_components controller. The video is FK-based trajectory visualization, not an RViz screen capture.

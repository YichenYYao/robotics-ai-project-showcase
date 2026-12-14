# ROS 2 & Gazebo — Category Report

**Evidence package:** 3 completed project(s), 9 indexed screenshot(s), and 3 representative demo video(s). Completion means the source, results, documentation, and evidence were collected for the stated scope; it does not mean every learned policy achieved robust performance.

## Demonstrated capabilities

ROS 2 launch and topic workflows, Nav2 goal execution, Gazebo simulation, SLAM map generation and saving, and MoveIt 2 motion planning with measured end-effector error.

## Project records

### TurtleBot3 Autonomous Navigation

- **Execution mode:** Open-source Reproduction / Simulation.
- **Technologies:** ROS 2 Jazzy, Gazebo Harmonic, Nav2 1.3.14, RViz2 14.1.24, TurtleBot3 Burger.
- **Implementation:** AMCL localization, Nav2 planning and control, ROS message capture and native RGB/RViz2.
- **Measured result:** NavigateToPose succeeded on two independently executed runs. The published native recording finished 0.226 m from the goal and includes a planner path, laser scans and both costmaps.
- **Limitations:** One known static map and goal. Error measured via AMCL localization.
- **Evidence:** [README](autonomous-navigation/README.md) · [Technical notes](autonomous-navigation/technical-notes.md) · [Source code](autonomous-navigation/src) · [Metadata](autonomous-navigation/project.json) · [Metrics](autonomous-navigation/metrics.json) · [Demo video](autonomous-navigation/media/demo-native.mp4) · [Screenshots](autonomous-navigation/media/screenshots/).

### TurtleBot3 SLAM Mapping in Gazebo

- **Execution mode:** Open-source Reproduction / Simulation / Custom Data Collection.
- **Technologies:** ROS 2 Jazzy, Gazebo Sim 8.15.0, slam_toolbox 2.8.5, ros_gz_bridge 1.0.25, Nav2 map_server 1.3.14, TurtleBot3 description 2.3.7, Python, NumPy, Matplotlib.
- **Implementation:** slam_toolbox asynchronous mapping with Ceres scan matching consumes /scan plus odom/TF. A project ROS node publishes a timed TwistStamped route and records /odom, /scan, /tf, /map and snapshots. Nav2 map_saver_cli exports the final grid as PGM/YAML.
- **Measured result:** TurtleBot3 Burger mapped a Gazebo indoor scene with slam_toolbox. The 50 s run recorded 50 scans, 2469 odometry messages, 15 map snapshots, and saved a 112×105 occupancy grid at 5 cm/cell.
- **Limitations:** Simulated Burger on one indoor world; no ground-truth trajectory or absolute map accuracy evaluation.; One initial scan was dropped while TF cache initialized; mapping continued for the full run.; Map and odometry use distinct frames; apply recorded map→odom TF before combining them.; Scripted mapping path does not test Nav2 goal arrival.; Media MP4 visualizes saved states and is not a live GUI recording.
- **Evidence:** [README](slam-mapping/README.md) · [Technical notes](slam-mapping/technical-notes.md) · [Source code](slam-mapping/src) · [Metadata](slam-mapping/project.json) · [Metrics](slam-mapping/runs/run-11/results/metrics.json) · [Demo video](slam-mapping/media/gmu-run-13/demo.mp4).

### Panda Cartesian Motion Planning with MoveIt 2

- **Execution mode:** Custom Implementation / Open-source Reproduction / Simulation.
- **Technologies:** ROS 2 Jazzy, MoveIt2 Panda resources 3.1.0, OMPL geometric::RRTConnect, mock_components / ros2_control, Python rclpy, SciPy, Matplotlib, imageio-ffmpeg.
- **Implementation:** A custom Python rclpy client sends moveit_msgs/action/MoveGroup for group panda_arm and end-effector panda_link8. The pose uses a 15 mm spherical position constraint and 0.08 rad orientation tolerance. FK uses the installed Panda URDF and saved joint states.
- **Measured result:** A ROS 2 MoveGroup action planned and executed a Panda end-effector goal through OMPL RRTConnect and the demo mock controller. The 53-point trajectory finished 13.46 mm from the target, inside its 15 mm tolerance.
- **Limitations:** Mock controller is not physical robot hardware.; Position goal allows 15 mm tolerance; observed FK error is 13.46 mm.; One stock demo-scene pose goal; no task-level grasp or dynamic obstacle test.; MP4 is an FK-based replay of returned joint trajectory, not a screen recording.
- **Evidence:** [README](moveit2-manipulation/README.md) · [Technical notes](moveit2-manipulation/technical-notes.md) · [Source code](moveit2-manipulation/src) · [Metadata](moveit2-manipulation/project.json) · [Metrics](moveit2-manipulation/runs/mock-panda-01/results/result.json) · [Demo video](moveit2-manipulation/media/gmu-mock-05/demo.mp4).

## Reproduction and interpretation

Use the linked project README and `reproduction.md` for the exact commands and pinned dependencies. The project metadata records execution mode, environment, sources, and licensing notes. Pretrained inference, fine-tuning, open-source reproduction, and custom implementation are labeled separately; do not infer real-hardware validation from simulation results.

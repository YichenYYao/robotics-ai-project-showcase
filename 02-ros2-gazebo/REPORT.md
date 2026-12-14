# ROS 2 & Gazebo — Project Report

**Evidence in this category:** 3 project(s), 19 embedded screenshot(s), 3 MP4 demo video(s), plus source code, result data, and reproduction notes. A completed evidence package means the stated experiment and its records are present; it does not imply broad generalization or robust real-world performance.

## Skills demonstrated

ROS 2 launch and topic workflows, Nav2 goal execution, Gazebo simulation, SLAM map generation and saving, and MoveIt 2 motion planning with measured end-effector error.

## TurtleBot3 Autonomous Navigation

**Execution mode:** Open-source Reproduction / Simulation.  
**Software / models:** ROS 2 Jazzy, Gazebo Harmonic, Nav2 1.3.14, RViz2 14.1.24, TurtleBot3 Burger.

### What was run

AMCL localization, Nav2 planning and control, ROS message capture and native RGB/RViz2.

### Results

NavigateToPose succeeded on two independently executed runs. The published native recording finished 0.226 m from the goal and includes a planner path, laser scans and both costmaps.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `passed` | Yes |
| `goal_error_m` | 0.2259 |
| `status` | 4 |
| `scan_messages` | 60 |

**Limitations:** One known static map and goal. Error measured via AMCL localization.

### Screenshots

![The overhead camera and map show the simulated indoor obstacle layout.](autonomous-navigation/media/screenshots/01-scene-and-map.png)

<sub>The overhead camera and map show the simulated indoor obstacle layout.</sub>

![The navigation replay shows the approach and both final costmap snapshots.](autonomous-navigation/media/screenshots/04-costmap-and-approach.png)

<sub>The navigation replay shows the approach and both final costmap snapshots.</sub>

### Demo video

[![Open TurtleBot3 Autonomous Navigation demo video](autonomous-navigation/media/screenshots/01-scene-and-map.png)](autonomous-navigation/media/demo-native.mp4)

[Open or download the MP4 demo](autonomous-navigation/media/demo-native.mp4)

**Project files:** [README](autonomous-navigation/README.md) · [Technical notes](autonomous-navigation/technical-notes.md) · [Source code](autonomous-navigation/src) · [Project metadata](autonomous-navigation/project.json) · [Raw metrics](autonomous-navigation/metrics.json).

## TurtleBot3 SLAM Mapping in Gazebo

**Execution mode:** Open-source Reproduction / Simulation / Custom Data Collection.  
**Software / models:** ROS 2 Jazzy, Gazebo Sim 8.15.0, slam_toolbox 2.8.5, ros_gz_bridge 1.0.25, Nav2 map_server 1.3.14, TurtleBot3 description 2.3.7, Python, NumPy, Matplotlib.

### What was run

slam_toolbox asynchronous mapping with Ceres scan matching consumes /scan plus odom/TF. A project ROS node publishes a timed TwistStamped route and records /odom, /scan, /tf, /map and snapshots. Nav2 map_saver_cli exports the final grid as PGM/YAML.

### Results

TurtleBot3 Burger mapped a Gazebo indoor scene with slam_toolbox. The 50 s run recorded 50 scans, 2469 odometry messages, 15 map snapshots, and saved a 112×105 occupancy grid at 5 cm/cell.

**Limitations:** Simulated Burger on one indoor world; no ground-truth trajectory or absolute map accuracy evaluation.; One initial scan was dropped while TF cache initialized; mapping continued for the full run.; Map and odometry use distinct frames; apply recorded map→odom TF before combining them.; Scripted mapping path does not test Nav2 goal arrival.; Media MP4 visualizes saved states and is not a live GUI recording.

### Result charts

![TurtleBot3 SLAM Mapping in Gazebo: 01 final map and odometry](slam-mapping/media/gmu-run-13/charts/01-final-map-and-odometry.png)

<sub>01 final map and odometry</sub>

![TurtleBot3 SLAM Mapping in Gazebo: 02 odometry trajectory](slam-mapping/media/gmu-run-13/charts/02-odometry-trajectory.png)

<sub>02 odometry trajectory</sub>

### Screenshots

![Final occupancy grid from slam_toolbox beside measured TurtleBot odometry path, kept in their labeled map and odom frames.](slam-mapping/media/gmu-run-13/screenshots/01-final-map-and-odometry.png)

<sub>Final occupancy grid from slam_toolbox beside measured TurtleBot odometry path, kept in their labeled map and odom frames.</sub>

![Time-colored x-y path from 2465 actual /odom messages.](slam-mapping/media/gmu-run-13/screenshots/02-odometry-trajectory.png)

<sub>Time-colored x-y path from 2465 actual /odom messages.</sub>

### Demo video

[![Open TurtleBot3 SLAM Mapping in Gazebo demo video](slam-mapping/media/gmu-run-13/screenshots/01-final-map-and-odometry.png)](slam-mapping/media/gmu-run-13/demo.mp4)

[Open or download the MP4 demo](slam-mapping/media/gmu-run-13/demo.mp4)

**Project files:** [README](slam-mapping/README.md) · [Technical notes](slam-mapping/technical-notes.md) · [Source code](slam-mapping/src) · [Project metadata](slam-mapping/project.json) · [Raw metrics](slam-mapping/runs/run-11/results/metrics.json).

## Panda Cartesian Motion Planning with MoveIt 2

**Execution mode:** Custom Implementation / Open-source Reproduction / Simulation.  
**Software / models:** ROS 2 Jazzy, MoveIt2 Panda resources 3.1.0, OMPL geometric::RRTConnect, mock_components / ros2_control, Python rclpy, SciPy, Matplotlib, imageio-ffmpeg.

### What was run

A custom Python rclpy client sends moveit_msgs/action/MoveGroup for group panda_arm and end-effector panda_link8. The pose uses a 15 mm spherical position constraint and 0.08 rad orientation tolerance. FK uses the installed Panda URDF and saved joint states.

### Results

A ROS 2 MoveGroup action planned and executed a Panda end-effector goal through OMPL RRTConnect and the demo mock controller. The 53-point trajectory finished 13.46 mm from the target, inside its 15 mm tolerance.

**Limitations:** Mock controller is not physical robot hardware.; Position goal allows 15 mm tolerance; observed FK error is 13.46 mm.; One stock demo-scene pose goal; no task-level grasp or dynamic obstacle test.; MP4 is an FK-based replay of returned joint trajectory, not a screen recording.

### Result charts

![Panda Cartesian Motion Planning with MoveIt 2: 06 joint position](moveit2-manipulation/media/gmu-mock-05/charts/06-joint-position.png)

<sub>06 joint position</sub>

![Panda Cartesian Motion Planning with MoveIt 2: 07 joint velocity](moveit2-manipulation/media/gmu-mock-05/charts/07-joint-velocity.png)

<sub>07 joint velocity</sub>

### Screenshots

![Kinematic Panda arm and synchronized joint trajectory at 0.00 s, reconstructed from the actual MoveIt2 returned joint trajectory and the installed Panda URDF.](moveit2-manipulation/media/gmu-mock-05/screenshots/01-start-state.png)

<sub>Kinematic Panda arm and synchronized joint trajectory at 0.00 s, reconstructed from the actual MoveIt2 returned joint trajectory and the installed Panda URDF.</sub>

![Kinematic Panda arm and synchronized joint trajectory at 1.20 s, reconstructed from the actual MoveIt2 returned joint trajectory and the installed Panda URDF.](moveit2-manipulation/media/gmu-mock-05/screenshots/02-arm-motion-early.png)

<sub>Kinematic Panda arm and synchronized joint trajectory at 1.20 s, reconstructed from the actual MoveIt2 returned joint trajectory and the installed Panda URDF.</sub>

### Demo video

[![Open Panda Cartesian Motion Planning with MoveIt 2 demo video](moveit2-manipulation/media/gmu-mock-05/screenshots/01-start-state.png)](moveit2-manipulation/media/gmu-mock-05/demo.mp4)

[Open or download the MP4 demo](moveit2-manipulation/media/gmu-mock-05/demo.mp4)

**Project files:** [README](moveit2-manipulation/README.md) · [Technical notes](moveit2-manipulation/technical-notes.md) · [Source code](moveit2-manipulation/src) · [Project metadata](moveit2-manipulation/project.json) · [Raw metrics](moveit2-manipulation/runs/mock-panda-01/results/result.json).

---

Results are tied to the stated implementation mode and test scope. Simulation, public-dataset replay, pretrained inference, fine-tuning, and training from scratch are distinct claims; use the project documentation and source records to interpret each one.

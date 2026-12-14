# Panda Cartesian Motion Planning with MoveIt 2

## Overview
A custom ROS 2 Python action client sent a Cartesian pose goal to MoveIt's `MoveGroup` action for the Panda arm. MoveIt planned with OMPL `geometric::RRTConnect` and executed through the demo's `mock_components` controller. The action returned success, and controller logs confirm the trajectory reached its goal. This was a simulated controller run, not physical hardware.

## Technical Objectives
- Specify a tool pose in the Panda base frame with explicit position/orientation tolerances.
- Request collision-aware planning from MoveIt 2 and execute through a mock controller.
- Save joint trajectories and reconstruct the tool path with forward kinematics from the installed Panda URDF.

## Technology Stack
ROS 2 Jazzy, MoveIt Panda resources 3.1.0, OMPL RRTConnect, mock ros2_control components, Python `rclpy`, MoveIt action messages, SciPy, Matplotlib and Pillow. The project-local `.venv` reuses Ubuntu ROS/scientific packages and installs `imageio-ffmpeg` for H.264 export.

## System Architecture
`src/send_pose_goal.py` submits one `moveit_msgs/action/MoveGroup` goal. The `move_group` node loads the Panda SRDF/URDF, OMPL pipeline and mock controllers. Action results and controller logs are saved under `runs/mock-panda-01/`. `src/render_trajectory.py` computes FK from returned joint states and the installed Panda URDF, then exports plots, screenshots and a replay video.

## Algorithm Explanation
The goal is represented as a 15 mm spherical position constraint around `(0.42, 0.18, 0.42) m` in `panda_link0`, plus identity orientation with 0.08 rad axis tolerances. OMPL RRTConnect searches a collision-aware path in seven-joint configuration space. MoveIt's configured pipeline time-parameterizes the path and sends it to `panda_arm_controller` via FollowJointTrajectory. The demo uses mock hardware components.

## Implementation Details
The client uses group `panda_arm`, tip `panda_link8`, five planning attempts, an 8 s planning budget and 0.2 velocity/acceleration scaling. The returned trajectory has 53 points spanning 5.136 s. Independent FK from the official Panda URDF gives final tip position `[0.43164, 0.18579, 0.41649] m`, 13.46 mm from the goal and inside the 15 mm position region. MoveIt returned error code 1; controller logs report `Goal reached, success!` and execution status `SUCCEEDED`.

## Experimental Setup and Results
Local Ubuntu 24.04.5, ROS 2 Jazzy and MoveIt Panda config 3.1.0. `demo.launch.py` starts the planning scene and mock controllers. Action wall time was 5.284 s; trajectory duration was 5.136 s. No real robot, external API or GPU was used. Three analysis charts and five 1920×1080 kinematic/trajectory visualizations come from the returned joint path. The MP4 replays saved states at 3× time expansion for 15.9 s.

## Limitations
This validates one pose goal in the stock Panda demo scene, not an independently designed collision world or grasping task. Mock controllers do not model actuator tracking error, latency, calibration, safety behavior or contact. Cartesian position is constrained within a 15 mm sphere, not exact equality. The MP4 is an FK-based kinematic replay, not a screen recording of RViz. FK uses the installed official Panda URDF.

## Installation
ROS 2 Jazzy and `moveit_resources_panda_moveit_config` are required. Create the project environment with system packages enabled and install the H.264 helper:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
```

## Reproduction Instructions
Terminal 1:

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=48 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch moveit_resources_panda_moveit_config demo.launch.py
```

Terminal 2: `python3 src/send_pose_goal.py --out runs/<new-run>/results --x 0.42 --y 0.18 --z 0.42`. Use a new run path. After saving the action result and trajectory, render with `.venv/bin/python src/render_trajectory.py --run-dir runs/<new-run> --media-dir media/<new-media-run>`.

## References
- MoveIt 2 tutorials: https://moveit.picknik.ai/main/doc/tutorials/tutorials.html
- Motion planning pipeline: https://moveit.picknik.ai/main/doc/examples/motion_planning_pipeline/motion_planning_pipeline_tutorial.html
- Panda URDF, meshes and configuration: https://github.com/moveit/moveit_resources

## Attribution
Panda URDF, meshes, semantic configuration and demo launch originate from the official `moveit_resources` repository and installed ROS packages (BSD license declared in package metadata). The action client, goal parameters, FK visualization, result export and renderer are custom portfolio implementation.

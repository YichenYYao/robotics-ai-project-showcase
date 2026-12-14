# TurtleBot3 Autonomous Navigation

## Overview and results

A simulated TurtleBot3 Burger reached the Nav2 `NavigateToPose` goal at (−0.65, −0.65) m. The final map-frame error was 0.226 m against a 0.25 m acceptance threshold. The recorded run contains RGB, laser returns, 36 pose samples, the planner path and both costmaps. The independent GPU-container run also succeeded with 0.230 m error.

## Implementation and experimental setup

Gazebo Harmonic simulated the TurtleBot3 in a static indoor world with the standard TurtleBot3 obstacle layout. ROS 2 Jazzy bridged odometry, transforms, clock, lidar and the overhead camera. AMCL localized against the bundled map. Nav2 used the recorded Burger parameters to plan and execute the goal using local and global obstacle layers. The capture client used TF to measure the final map-frame position.

The final native recording used the local Intel integrated graphics display for Gazebo and a separate virtual display for RViz2. The native demo pairs recorded RGB and RViz2 screen capture by local recording time. It holds the earliest overhead frame before the first camera sample and holds a closing result card. A second demo plots the recorded ROS messages and uses the final costmap snapshots as static panels.

## Artifacts

- [Native Gazebo and RViz2 demo](media/demo-native.mp4)
- [Telemetry replay](media/demo.mp4)
- [Metrics](metrics.json)
- [Native run telemetry](runs/local-media96/results/telemetry.jsonl)
- [Independent workstation metrics](runs/gmu-container01/results/metrics.json)
- [Sources](sources.md)
- [Technical notes](technical-notes.md)
- [Requirements](requirements.txt)
- [Reproduction](reproduction.md)

## Limitations

One route in a known static world. Endpoint error is measured from the localization transform. There is no claim about dynamic obstacle avoidance or operation on a physical robot.

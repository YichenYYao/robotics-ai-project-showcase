# Reproduction

Use ROS 2 Jazzy, TurtleBot3 Burger, Nav2 and Gazebo Harmonic. For the saved local native capture, use a working hardware OpenGL display for Gazebo and an isolated Xvfb for RViz. Run from the project root, pass a project-local Xvfb package root, and use a new output folder.

```bash
bash src/record_local.sh runs/reproduction /path/to/project-local-xvfb-root
```

If TurtleBot3 is installed in a ROS overlay, set TURTLEBOT_WORKSPACE_SETUP to its setup script. An independent container method is included under [the container run](runs/gmu-container01/Dockerfile), with its [entry point](runs/gmu-container01/run-container.sh). It uses an available NVIDIA container runtime with graphics capabilities. The task succeeds when Nav2 returns SUCCEEDED, the map-frame goal error is at most 0.25 m, and map, path, scan and both costmaps have been received.

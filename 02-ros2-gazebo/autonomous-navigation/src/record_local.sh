#!/usr/bin/env bash
# Run Gazebo on the host OpenGL display and record only the isolated RViz display.
set -eo pipefail
if [[ $# -ne 2 || -e "$1" ]]; then
    echo "Usage: $0 NEW_RUN_DIR XVFB_PACKAGE_ROOT" >&2
    exit 2
fi
run=$(realpath -m "$1")
xroot=$(realpath "$2")
project=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$run"
source /opt/ros/jazzy/setup.bash
if [[ -n "${TURTLEBOT_WORKSPACE_SETUP:-}" ]]; then source "$TURTLEBOT_WORKSPACE_SETUP"; fi
export ROS_DOMAIN_ID=96 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST GZ_PARTITION=portfolio_nav96 GZ_IP=127.0.0.1
export TURTLEBOT3_MODEL=burger ROS_LOG_DIR="$run/ros-logs"
export GZ_SIM_RESOURCE_PATH="$(ros2 pkg prefix --share turtlebot3_gazebo)/models"
nav=$(ros2 pkg prefix --share turtlebot3_navigation2)
base="$project/runs/local-media95"
cp "$base/world.sdf" "$base/launch_gazebo.launch.py" "$base/capture_camera.py" "$nav/map/map.pgm" "$nav/map/map.yaml" "$run"
cd "$run"
python3 - "$nav" "$run" <<'PY'
from pathlib import Path
import sys
import yaml
nav, run = map(Path, sys.argv[1:])
cfg = yaml.safe_load((nav/"param/burger.yaml").read_text())
cfg["map_server"]["ros__parameters"]["yaml_filename"] = str(run/"map.yaml")
cfg["amcl"]["ros__parameters"].update(set_initial_pose=True, initial_pose=dict(x=-2.0,y=-.5,z=0.0,yaw=0.0))
with open("nav_params.yaml","x") as f:
    yaml.safe_dump(cfg,f,sort_keys=False)
rviz = yaml.safe_load((nav/"rviz/tb3_navigation2.rviz").read_text())
rviz["Window Geometry"].update(X=25,Y=25,Width=1720,Height=990)
view = rviz["Visualization Manager"]["Views"]["Current"]
view.update(X=-.95,Y=-.55,Scale=158)
with open("portfolio.rviz","x") as f:
    yaml.safe_dump(rviz,f,sort_keys=False)
PY
ulimit -c 0
timeout -s INT -k 10s 250s ros2 launch "$run/launch_gazebo.launch.py" > gazebo.log 2>&1 & sim=$!
timeout -s INT -k 10s 250s ros2 run ros_gz_bridge parameter_bridge '/portfolio_camera@sensor_msgs/msg/Image[gz.msgs.Image' > camera.log 2>&1 & bridge=$!
trap 'kill -INT "$sim" "$bridge" ${nav_pid:-} ${xvfb:-} ${rviz:-} 2>/dev/null || true' EXIT
timeout 50s ros2 topic echo /scan sensor_msgs/msg/LaserScan --once > lidar-probe.log 2>&1
timeout -s INT -k 10s 200s ros2 launch nav2_bringup bringup_launch.py use_sim_time:=True map:="$run/map.yaml" params_file:="$run/nav_params.yaml" use_composition:=False > nav2.log 2>&1 & nav_pid=$!
LD_LIBRARY_PATH="$xroot/usr/lib/x86_64-linux-gnu" "$xroot/usr/bin/Xvfb" :96 -screen 0 1920x1080x24 -nolisten tcp > xvfb.log 2>&1 & xvfb=$!
sleep 1
DISPLAY=:96 LIBGL_ALWAYS_SOFTWARE=1 timeout -k 5s 130s rviz2 -d "$run/portfolio.rviz" --ros-args -p use_sim_time:=true > rviz.log 2>&1 & rviz=$!
for i in $(seq 1 32); do if timeout 2s ros2 lifecycle get /bt_navigator | grep -q '^active'; then break; fi; sleep .5; done
mkdir -p results
DISPLAY=:96 xwininfo -root -tree > rviz-window.log
DISPLAY=:96 gst-launch-1.0 -q ximagesrc use-damage=false num-buffers=270 show-pointer=false '!' video/x-raw,framerate=15/1 '!' videoconvert '!' video/x-raw,format=I420 '!' x264enc speed-preset=ultrafast tune=zerolatency '!' mp4mux '!' filesink location=results/rviz.mp4 > rviz-record.log 2>&1 & recorder=$!
sleep 2
timeout -k 5s 140s python3 "$run/capture_camera.py" --output "$run/results" > capture.log 2>&1
wait "$recorder"

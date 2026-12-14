#!/usr/bin/env bash
set -eo pipefail
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
RUN="$PROJECT/runs/${SLAM_RUN_NAME:-run-01}"
mkdir -p "$RUN/results" "$RUN/logs"
test ! -e "$RUN/.started"
touch "$RUN/.started"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-49}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
source /opt/ros/jazzy/setup.bash
if [[ -n "${TURTLEBOT_WORKSPACE_SETUP:-}" ]]; then source "$TURTLEBOT_WORKSPACE_SETUP"; fi
export GZ_PARTITION="${GZ_PARTITION:-portfolio_slam${ROS_DOMAIN_ID}}"
export GZ_IP=127.0.0.1
export TURTLEBOT3_MODEL=burger
export GZ_SIM_RESOURCE_PATH="$(ros2 pkg prefix --share turtlebot3_gazebo)/models"
test -f "$RUN/world.sdf" || cp "$PROJECT/assets/world.sdf" "$RUN/world.sdf"
cp "$PROJECT/configs/launch_gazebo.launch.py" "$RUN/launch_gazebo.launch.py"
gz_pid=""; spawn_pid=""; slam_pid=""
cleanup(){
  set +e
  for pid in "$slam_pid" "$spawn_pid" "$gz_pid"; do
    test -n "$pid" && kill -INT -- "-$pid" 2>/dev/null
  done
  sleep 2
  for pid in "$slam_pid" "$spawn_pid" "$gz_pid"; do
    test -n "$pid" && kill -TERM -- "-$pid" 2>/dev/null
  done
}
trap cleanup EXIT INT TERM
setsid ros2 launch "$RUN/launch_gazebo.launch.py" >"$RUN/logs/gazebo.log" 2>&1 & gz_pid=$!
echo "$gz_pid" > "$RUN/gazebo.pid"
echo 'waiting for bridged scan' | tee "$RUN/logs/startup.log"
if ! timeout 35s ros2 topic echo --no-daemon /scan sensor_msgs/msg/LaserScan --once --qos-profile sensor_data >"$RUN/logs/scan-smoke.log" 2>&1; then echo 'scan topic smoke failed' | tee -a "$RUN/logs/startup.log"; exit 10; fi
if ! timeout 35s ros2 topic echo --no-daemon /odom nav_msgs/msg/Odometry --once >"$RUN/logs/odom-smoke.log" 2>&1; then echo 'odom topic smoke failed' | tee -a "$RUN/logs/startup.log"; exit 11; fi
setsid ros2 launch slam_toolbox online_async_launch.py use_sim_time:=true slam_params_file:="$PROJECT/configs/mapper.yaml" >"$RUN/logs/slam-toolbox.log" 2>&1 & slam_pid=$!
echo "$slam_pid" > "$RUN/slam.pid"
echo 'waiting for SLAM map' | tee -a "$RUN/logs/startup.log"
for i in $(seq 1 30); do
  if ros2 topic list --no-daemon 2>/dev/null | grep -qx '/map'; then break; fi
  sleep 1
done
if ! timeout 30s ros2 topic echo --no-daemon /map nav_msgs/msg/OccupancyGrid --once >"$RUN/logs/map-smoke.log" 2>&1; then echo 'map topic smoke failed' | tee -a "$RUN/logs/startup.log"; exit 12; fi
python3 "$PROJECT/src/slam_capture.py" --out "$RUN/results" --duration 50 2>&1 | tee "$RUN/logs/capture.log"
if ros2 run nav2_map_server map_saver_cli -f "$RUN/results/saved-map" --ros-args -p save_map_timeout:=15.0 >"$RUN/logs/map-save.log" 2>&1; then python3 - "$RUN/results/metrics.json" <<'PYMAP'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1]); d=json.loads(p.read_text()); d["map_service_saved"]=(p.parent/"saved-map.yaml").is_file() and (p.parent/"saved-map.pgm").is_file(); d["map_saved_files"]=["saved-map.yaml","saved-map.pgm"] if d["map_service_saved"] else []; p.write_text(json.dumps(d,indent=2)+"\n")
PYMAP
fi
echo 'stopping owned ROS and Gazebo processes' | tee -a "$RUN/logs/startup.log"

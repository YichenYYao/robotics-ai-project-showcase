"""Send one NavigateToPose goal and capture measured TF, plans, lidar and grids."""
import argparse
import json
import math
from pathlib import Path
import time

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Path as PathMessage
import rclpy
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener


def xy(message):
    return [float(message.x), float(message.y)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--x", type=float, default=-.65)
    parser.add_argument("--y", type=float, default=-.65)
    args, ros_args = parser.parse_known_args()
    output = args.output
    output.mkdir(exist_ok=True)
    rclpy.init(args=ros_args)
    node = rclpy.create_node("portfolio_capture", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
    initial = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    client = ActionClient(node, NavigateToPose, "/navigate_to_pose")
    latest = {}
    streams = set()
    scans = 0

    def record(key, msg):
        nonlocal scans
        latest[key] = msg
        streams.add(key)
        scans += key == "scan"

    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    topics = (
        ("scan", "/scan", LaserScan, qos_profile_sensor_data),
        ("plan", "/plan", PathMessage, 10),
        ("map", "/map", OccupancyGrid, latched),
        ("global_costmap", "/global_costmap/costmap", OccupancyGrid, latched),
        ("local_costmap", "/local_costmap/costmap", OccupancyGrid, latched),
    )
    subscriptions = [node.create_subscription(kind, topic, lambda msg, key=key: record(key, msg), qos)
                     for key, topic, kind, qos in topics]

    def spin(seconds):
        stop = time.monotonic() + seconds
        while time.monotonic() < stop:
            rclpy.spin_once(node, timeout_sec=.1)

    for _ in range(12):
        spin(1)
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.pose.pose.position.x = -2.0
        msg.pose.pose.position.y = -.5
        msg.pose.pose.orientation.w = 1.0
        msg.pose.covariance[0] = .03
        msg.pose.covariance[7] = .03
        msg.pose.covariance[35] = .04
        initial.publish(msg)
        if client.server_is_ready() and "scan" in latest:
            break
    spin(3)
    if not client.server_is_ready():
        raise RuntimeError(f"Nav2 never became ready, streams={sorted(streams)}")
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = "map"
    goal.pose.header.stamp = node.get_clock().now().to_msg()
    goal.pose.pose.position.x = args.x
    goal.pose.pose.position.y = args.y
    goal.pose.pose.orientation.w = 1.0
    future = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, future, timeout_sec=10)
    if not future.done() or not future.result().accepted:
        raise RuntimeError("NavigateToPose goal was rejected or timed out")
    handle = future.result()
    result_future = handle.get_result_async()
    trajectory = []
    begin = node.get_clock().now().nanoseconds
    until = time.monotonic() + 105
    with (output / "telemetry.jsonl").open("x") as file:
        while time.monotonic() < until:
            spin(.22)
            try:
                transform = buffer.lookup_transform("map", "base_link", Time()).transform
            except TransformException:
                continue
            rotation = transform.rotation
            yaw = math.atan2(2 * (rotation.w * rotation.z + rotation.x * rotation.y),
                             1 - 2 * (rotation.y ** 2 + rotation.z ** 2))
            row = dict(time_s=(node.get_clock().now().nanoseconds - begin) / 1e9,
                       robot=xy(transform.translation), yaw=yaw)
            trajectory.append(row)
            plan = latest.get("plan")
            scan = latest.get("scan")
            if plan:
                row["plan"] = [xy(pose.pose.position) for pose in plan.poses]
            if scan:
                row["scan"] = [[scan.angle_min + i * scan.angle_increment, value]
                               for i, value in enumerate(scan.ranges) if math.isfinite(value) and scan.range_min <= value <= scan.range_max]
            file.write(json.dumps(row, allow_nan=False) + "\n")
            if result_future.done():
                break
    if not result_future.done():
        handle.cancel_goal_async()
        spin(1)
    for key in ("map", "global_costmap", "local_costmap"):
        if key in latest:
            grid = latest[key]
            with (output / f"{key}.json").open("x") as file:
                json.dump(dict(frame=grid.header.frame_id, origin=xy(grid.info.origin.position),
                               width=grid.info.width, height=grid.info.height,
                               resolution=grid.info.resolution, data=list(grid.data)), file)
    error = math.dist(trajectory[-1]["robot"], [args.x, args.y]) if trajectory else None
    status = result_future.result().status if result_future.done() else None
    metrics = dict(status=status, goal_xy_m=[args.x, args.y], final_xy_m=trajectory[-1]["robot"] if trajectory else None,
                   goal_error_m=error, scan_messages=scans, recorded_samples=len(trajectory), streams=sorted(streams),
                   passed=status == GoalStatus.STATUS_SUCCEEDED and error is not None and error <= .25
                   and {"map", "scan", "plan", "global_costmap", "local_costmap"} <= streams)
    with (output / "metrics.json").open("x") as file:
        json.dump(metrics, file, indent=2)
    print(json.dumps(metrics, indent=2))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

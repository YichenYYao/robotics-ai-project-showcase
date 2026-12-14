#!/usr/bin/env python3
"""Plan a waypoint route in CARLA and record a closed-loop vehicle run."""
import argparse
import csv
import heapq
import json
import math
import queue
import itertools
from pathlib import Path

import carla


def key(wp):
    return (wp.road_id, wp.section_id, wp.lane_id, round(wp.s, 1))


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def plan_route(road, start, goal, limit=30000):
    """A* over CARLA's directed driving-waypoint graph (2 m edge spacing)."""
    sk, gk = key(start), key(goal)
    serial = itertools.count()
    openq = [(distance(start.transform.location, goal.transform.location), 0.0, next(serial), sk, start)]
    came = {}
    cost = {sk: 0.0}
    seen = set()
    reached = None
    while openq and len(seen) < limit:
        _, g, _, current_key, current = heapq.heappop(openq)
        if current_key in seen:
            continue
        seen.add(current_key)
        if current_key == gk or distance(current.transform.location, goal.transform.location) < 2.2:
            reached = current_key
            break
        for nxt in current.next(2.0):
            nk = key(nxt)
            if nk in seen:
                continue
            step = distance(current.transform.location, nxt.transform.location)
            ng = g + step
            if ng < cost.get(nk, float("inf")):
                cost[nk] = ng
                came[nk] = (current_key, nxt)
                h = distance(nxt.transform.location, goal.transform.location)
                heapq.heappush(openq, (ng + h, ng, next(serial), nk, nxt))
    if reached is None:
        raise RuntimeError(f"A* found no waypoint route after expanding {len(seen)} nodes")
    nodes = [goal]
    cursor = reached
    while cursor != sk:
        prev, waypoint = came[cursor]
        nodes.append(waypoint)
        cursor = prev
    nodes.append(start)
    nodes.reverse()
    return nodes, len(seen)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=2450)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-ticks", type=int, default=900)
    ap.add_argument("--map", default="Town10HD_Opt")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(45)
    world = client.load_world(args.map)
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    actors = []
    try:
        road = world.get_map()
        blueprints = world.get_blueprint_library()
        spawns = road.get_spawn_points()
        candidates = []
        for i, a in enumerate(spawns):
            for j, b in enumerate(spawns):
                straight = distance(a.location, b.location)
                if 55 <= straight <= 100:
                    candidates.append((straight, i, j))
        candidates.sort()
        route = None
        expanded = 0
        pair = None
        best_length = float("inf")
        for _, i, j in candidates[:60]:
            start = road.get_waypoint(spawns[i].location, lane_type=carla.LaneType.Driving)
            goal = road.get_waypoint(spawns[j].location, lane_type=carla.LaneType.Driving)
            if not start or not goal:
                continue
            try:
                trial, count = plan_route(road, start, goal)
            except RuntimeError:
                continue
            length = sum(distance(x.transform.location, y.transform.location) for x, y in zip(trial, trial[1:]))
            if 55 <= length < best_length and len(trial) >= 20:
                route, expanded, pair, best_length = trial, count, (i, j), length
                if length <= 95:
                    break
        if route is None:
            raise RuntimeError("Could not find a directed route of at least 55 m between CARLA spawn points")
        with (args.output / "planned-waypoints.csv").open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "x_m", "y_m", "z_m", "yaw_deg", "road_id", "lane_id", "s_m"])
            for i, wp in enumerate(route):
                t = wp.transform
                w.writerow([i, t.location.x, t.location.y, t.location.z, t.rotation.yaw, wp.road_id, wp.lane_id, wp.s])
        route_length = sum(distance(a.transform.location, b.transform.location) for a, b in zip(route, route[1:]))
        initial = route[0].transform
        initial.location.z += 0.35
        car = world.spawn_actor(blueprints.find("vehicle.lincoln.mkz_2017"), initial)
        actors.append(car)
        cam_bp = blueprints.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", "960")
        cam_bp.set_attribute("image_size_y", "540")
        cam_bp.set_attribute("fov", "90")
        cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=-5.5, z=2.8), carla.Rotation(pitch=-12)), attach_to=car)
        actors.append(cam)
        collisions = []
        col = world.spawn_actor(blueprints.find("sensor.other.collision"), carla.Transform(), attach_to=car)
        actors.append(col)
        col.listen(lambda e: collisions.append({"frame": e.frame, "intensity": e.normal_impulse.length()}))
        images = queue.Queue()
        cam.listen(images.put)
        for _ in range(8):
            world.tick()
        while not images.empty():
            images.get_nowait()
        rows = []
        idx = 0
        with (args.output / "camera.bgra").open("xb") as raw:
            for tick in range(args.max_ticks):
                pose = car.get_transform()
                while idx + 1 < len(route) - 1 and distance(route[idx].transform.location, pose.location) < 7.0:
                    idx += 1
                target_idx = min(idx + 4, len(route) - 1)
                target = route[target_idx].transform.location
                yaw = pose.rotation.yaw
                heading = math.degrees(math.atan2(target.y - pose.location.y, target.x - pose.location.x))
                err = (heading - yaw + 180) % 360 - 180
                steer = max(-0.65, min(0.65, err / 38.0))
                speed = car.get_velocity().length()
                drive = 0.32 * (7.0 - speed)
                throttle = max(0.0, min(0.65, drive))
                brake = max(0.0, min(0.6, -drive))
                car.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer))
                frame = world.tick()
                image = images.get(timeout=15)
                while image.frame < frame:
                    image = images.get(timeout=15)
                if image.frame != frame:
                    raise RuntimeError(f"Camera frame mismatch: expected {frame}, got {image.frame}")
                raw.write(image.raw_data)
                pose = car.get_transform()
                loc = pose.location
                next_wp = road.get_waypoint(loc, lane_type=carla.LaneType.Driving)
                center_err = distance(loc, next_wp.transform.location) if next_wp else float("nan")
                rows.append({"frame": frame, "time_s": (tick + 1) * 0.05, "x_m": loc.x, "y_m": loc.y,
                             "z_m": loc.z, "yaw_deg": pose.rotation.yaw, "speed_m_s": car.get_velocity().length(),
                             "steer": steer, "throttle": throttle, "brake": brake,
                             "route_waypoint_index": idx, "distance_to_goal_m": distance(loc, route[-1].transform.location),
                             "distance_to_lane_center_m": center_err})
                if rows[-1]["distance_to_goal_m"] < 4.0:
                    break
        with (args.output / "trajectory.csv").open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        travelled = sum(distance(carla.Location(a["x_m"], a["y_m"]), carla.Location(b["x_m"], b["y_m"])) for a, b in zip(rows, rows[1:]))
        metrics = {"server_version": client.get_server_version(), "map": road.name.split("/")[-1],
                   "route_algorithm": "A* over directed CARLA driving waypoints, 2 m graph spacing",
                   "spawn_pair_indices": list(pair), "expanded_waypoint_nodes": expanded,
                   "planned_waypoint_count": len(route), "planned_route_length_m": route_length,
                   "actual_travel_distance_m": travelled, "simulation_seconds": rows[-1]["time_s"],
                   "sample_rate_hz": 20, "frame_count": len(rows), "final_goal_distance_m": rows[-1]["distance_to_goal_m"],
                   "mean_speed_m_s": sum(r["speed_m_s"] for r in rows) / len(rows),
                   "collision_events": len(collisions), "collisions": collisions,
                   "route_reached": rows[-1]["distance_to_goal_m"] < 4.0,
                   "coordinate_frame": "CARLA map world coordinates; x/y/z metres, yaw degrees"}
        (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics, indent=2))
    finally:
        for actor in reversed(actors):
            try: actor.destroy()
            except Exception: pass
        world.apply_settings(original)


if __name__ == "__main__":
    main()

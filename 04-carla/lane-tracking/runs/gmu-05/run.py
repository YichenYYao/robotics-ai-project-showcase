"""Drive a fixed-speed waypoint-tracking trial and record CARLA observations."""
import argparse
import csv
import json
import math
import queue
from pathlib import Path

import carla


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=2200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(45)
    world = client.get_world()
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    actors = []
    try:
        road = world.get_map()
        blueprint = world.get_blueprint_library()
        def route_score(spawn):
            waypoint = road.get_waypoint(spawn.location)
            initial = waypoint
            for _ in range(35):
                candidates = waypoint.next(2.0)
                if len(candidates) != 1 or candidates[0].is_junction:
                    break
                next_waypoint = candidates[0]
                if abs((next_waypoint.transform.rotation.yaw - initial.transform.rotation.yaw + 180) % 360 - 180) > 25:
                    break
                waypoint = next_waypoint
            return waypoint.transform.location.distance(initial.transform.location)

        spawn = max(road.get_spawn_points(), key=route_score)
        if route_score(spawn) < 45:
            raise RuntimeError("Map lacks a sufficiently long non-junction lane segment")
        start = road.get_waypoint(spawn.location)
        transform = start.transform
        transform.location.z += 0.3
        car = world.spawn_actor(blueprint.find("vehicle.lincoln.mkz_2017"), transform)
        actors.append(car)
        camera_bp = blueprint.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", "1280")
        camera_bp.set_attribute("image_size_y", "720")
        camera = world.spawn_actor(camera_bp, carla.Transform(carla.Location(x=-5.5, z=2.8), carla.Rotation(pitch=-12)), attach_to=car)
        actors.append(camera)
        collisions = []
        sensor = world.spawn_actor(blueprint.find("sensor.other.collision"), carla.Transform(), attach_to=car)
        actors.append(sensor)
        sensor.listen(lambda event: collisions.append(event.frame))
        images = queue.Queue()
        camera.listen(images.put)
        rows = []
        target = start
        for _ in range(8):
            world.tick()
        while not images.empty():
            images.get_nowait()
        with (args.output / "camera.bgra").open("xb") as raw:
            for tick in range(300):
                pose = car.get_transform()
                while (target.transform.location - pose.location).dot(pose.get_forward_vector()) < 8.0:
                    successors = target.next(2.0)
                    if not successors:
                        raise RuntimeError("Waypoint chain ended")
                    target = min(successors, key=lambda wp: abs((wp.transform.rotation.yaw - target.transform.rotation.yaw + 180) % 360 - 180))
                angle = math.degrees(math.atan2(target.transform.location.y - pose.location.y, target.transform.location.x - pose.location.x))
                heading_error = (angle - pose.rotation.yaw + 180) % 360 - 180
                speed = car.get_velocity().length()
                steer = max(-0.65, min(0.65, heading_error / 40))
                drive = 0.35 * (4.5 - speed)
                car.apply_control(carla.VehicleControl(throttle=max(0, min(0.65, drive)), steer=steer, brake=max(0, min(0.6, -drive))))
                frame = world.tick()
                image = images.get(timeout=15)
                while image.frame < frame:
                    image = images.get(timeout=15)
                if image.frame != frame:
                    raise RuntimeError("Camera frame is not synchronized with the simulation")
                raw.write(image.raw_data)
                pose = car.get_transform()
                waypoint = road.get_waypoint(pose.location, lane_type=carla.LaneType.Driving)
                center = waypoint.transform.location
                right = waypoint.transform.get_right_vector()
                error = (pose.location.x - center.x) * right.x + (pose.location.y - center.y) * right.y
                rows.append(dict(frame=frame, time_s=(tick + 1) * 0.05, x_m=pose.location.x, y_m=pose.location.y,
                                 center_x_m=center.x, center_y_m=center.y, lateral_error_m=error,
                                 speed_m_s=car.get_velocity().length(), steer=steer))
        with (args.output / "trajectory.csv").open("x") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        result = dict(server_version=client.get_server_version(), map=road.name.split("/")[-1], frames=len(rows),
                      distance_m=sum(math.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"]) for a, b in zip(rows, rows[1:])),
                      rms_lane_center_error_m=math.sqrt(sum(row["lateral_error_m"] ** 2 for row in rows) / len(rows)),
                      max_abs_lane_center_error_m=max(abs(row["lateral_error_m"]) for row in rows),
                      collision_events=len(collisions))
        with (args.output / "metrics.json").open("x") as file:
            json.dump(result, file, indent=2)
        print(json.dumps(result, indent=2))
    finally:
        for actor in reversed(actors):
            actor.destroy()
        world.apply_settings(original)


if __name__ == "__main__":
    main()

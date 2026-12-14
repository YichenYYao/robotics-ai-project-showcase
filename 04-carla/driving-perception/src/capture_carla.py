#!/usr/bin/env python3
"""Record a short CARLA RGB camera run with nearby traffic participants."""
import argparse, csv, json, math, queue, subprocess, time
from pathlib import Path
import carla

p=argparse.ArgumentParser()
p.add_argument('--port',type=int,default=2288); p.add_argument('--tm-port',type=int,default=8088)
p.add_argument('--output',type=Path,required=True); p.add_argument('--seconds',type=int,default=12)
p.add_argument('--fps',type=int,default=20); p.add_argument('--traffic',type=int,default=10)
a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True); samples=a.output/'camera-samples'; samples.mkdir(exist_ok=False)
if (a.output/'camera.mp4').exists(): raise FileExistsError(a.output/'camera.mp4')
client=carla.Client('127.0.0.1',a.port); client.set_timeout(20)
world=client.load_world('Town10HD_Opt'); original=world.get_settings(); settings=world.get_settings(); settings.synchronous_mode=True; settings.fixed_delta_seconds=1/a.fps; world.apply_settings(settings)
tm=client.get_trafficmanager(a.tm_port); tm.set_synchronous_mode(True); tm.set_random_device_seed(410)
actors=[]; rows=[]; actor_rows=[]; ff=None
try:
    lib=world.get_blueprint_library(); points=world.get_map().get_spawn_points()
    if len(points)<3: raise RuntimeError('Town10HD_Opt has too few vehicle spawn points')
    ego_bp=lib.find('vehicle.lincoln.mkz_2017'); ego=world.try_spawn_actor(ego_bp,points[0])
    if ego is None: raise RuntimeError('Could not spawn ego vehicle at first CARLA spawn point')
    actors.append(ego); ego.set_autopilot(True,a.tm_port); tm.vehicle_percentage_speed_difference(ego,10)
    ranked=sorted(points[1:],key=lambda t:t.location.distance(points[0].location)); spawned=[]
    for tr in ranked:
        if tr.location.distance(points[0].location)<14: continue
        bp=lib.filter('vehicle.*')[len(spawned)%len(lib.filter('vehicle.*'))]
        other=world.try_spawn_actor(bp,tr)
        if other:
            actors.append(other); spawned.append(other); other.set_autopilot(True,a.tm_port); tm.distance_to_leading_vehicle(other,5.0)
        if len(spawned)>=a.traffic: break
    camera_bp=lib.find('sensor.camera.rgb'); camera_bp.set_attribute('image_size_x','1280'); camera_bp.set_attribute('image_size_y','720'); camera_bp.set_attribute('fov','105')
    camera=world.spawn_actor(camera_bp,carla.Transform(carla.Location(x=1.5,z=1.55),carla.Rotation(pitch=-5)),attach_to=ego); actors.append(camera)
    images=queue.Queue(maxsize=2); camera.listen(images.put)
    mp4=a.output/'camera.mp4'
    ff=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgra','-s','1280x720','-r',str(a.fps),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','22','-pix_fmt','yuv420p',str(mp4)],stdin=subprocess.PIPE)
    n=a.seconds*a.fps
    for i in range(n):
        frame_id=world.tick(); image=images.get(timeout=12)
        while image.frame<frame_id: image=images.get(timeout=12)
        if image.frame!=frame_id: raise RuntimeError(f'camera frame {image.frame} differs from world tick {frame_id}')
        ff.stdin.write(image.raw_data)
        if i%40==0: image.save_to_disk(str(samples/f'frame-{i:04d}.png'))
        et=ego.get_transform(); v=ego.get_velocity(); ctl=ego.get_control(); light=ego.get_traffic_light_state()
        rows.append({'frame':i,'time_s':i/a.fps,'x_m':et.location.x,'y_m':et.location.y,'z_m':et.location.z,'yaw_deg':et.rotation.yaw,'speed_m_s':math.sqrt(v.x*v.x+v.y*v.y+v.z*v.z),'steer':ctl.steer,'throttle':ctl.throttle,'brake':ctl.brake,'traffic_light':str(light)})
        for obj in spawned:
            if not obj.is_alive: continue
            t=obj.get_transform(); vel=obj.get_velocity()
            actor_rows.append({'frame':i,'time_s':i/a.fps,'actor_id':obj.id,'type_id':obj.type_id,'x_m':t.location.x,'y_m':t.location.y,'z_m':t.location.z,'yaw_deg':t.rotation.yaw,'speed_m_s':math.sqrt(vel.x*vel.x+vel.y*vel.y+vel.z*vel.z)})
    ff.stdin.close(); code=ff.wait(timeout=60)
    if code: raise RuntimeError(f'ffmpeg encoder exited {code}')
    for name,data in [('ego-trajectory.csv',rows),('traffic-actors.csv',actor_rows)]:
        with (a.output/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]) if data else ['frame','time_s']); w.writeheader(); w.writerows(data)
    metrics={'carla_version':client.get_server_version(),'map':'Town10HD_Opt','capture_seconds':a.seconds,'sample_rate_hz':a.fps,'camera_width':1280,'camera_height':720,'ego_frames':len(rows),'nearby_traffic_spawned':len(spawned),'traffic_actor_observations':len(actor_rows),'video':'camera.mp4','frame_samples':len(list(samples.glob('*.png'))),'coordinate_frame':'CARLA world coordinates (x,y,z in meters; yaw degrees)','limitations':'Traffic participants are CARLA Traffic Manager actors; this is a short simulated camera recording, not a real vehicle or real-world dataset.'}
    (a.output/'capture-metrics.json').write_text(json.dumps(metrics,indent=2)+'\n'); print(json.dumps(metrics,indent=2))
finally:
    if ff and ff.poll() is None:
        try: ff.stdin.close(); ff.terminate(); ff.wait(timeout=10)
        except Exception: ff.kill()
    # Use server-side ID commands: Python actor proxies can become stale after Traffic Manager
    # teardown or world resets, and calling actor.destroy() on one can abort the native API.
    try:
        ids=[getattr(actor,"id",None) for actor in reversed(actors)]
        ids=[actor_id for actor_id in ids if actor_id is not None]
        if ids: client.apply_batch_sync([carla.command.DestroyActor(actor_id) for actor_id in ids],False)
    except Exception as exc:
        print(f"Actor cleanup request warning: {exc}")
    try: tm.set_synchronous_mode(False)
    finally: world.apply_settings(original)

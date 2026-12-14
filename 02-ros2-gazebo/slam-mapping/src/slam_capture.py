#!/usr/bin/env python3
"""Drive the simulated TurtleBot and record SLAM inputs, map, TF and odometry."""
import argparse, csv, json, math, time, os
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry, OccupancyGrid
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage
from PIL import Image

class Capture(Node):
    def __init__(self, out: Path, duration: float):
        super().__init__('portfolio_slam_capture')
        self.out=out; self.duration=duration; self.start=time.monotonic()
        # TurtleBot3 Jazzy bridge maps /cmd_vel as TwistStamped.
        self.cmd_pub=self.create_publisher(TwistStamped,'/cmd_vel',10)
        self.create_subscription(Odometry,'/odom',self.odom_cb,qos_profile_sensor_data)
        self.create_subscription(LaserScan,'/scan',self.scan_cb,qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid,'/map',self.map_cb,10)
        self.create_subscription(TFMessage,'/tf',self.tf_cb,50)
        self.odom=[]; self.scans=[]; self.tfs=[]; self.snapshots=[]; self.grid=None; self.meta=None
        self.last_scan_wall=0.; self.last_map_wall=0.; self.last_tf_wall=0.; self.commands=[]
        self.timer=self.create_timer(.1,self.tick)
        self.get_logger().info(f'Capturing {duration:.1f} seconds of timed velocity commands and SLAM topics')
    def elapsed(self): return time.monotonic()-self.start
    def tick(self):
        t=self.elapsed(); m=TwistStamped(); phase='stop'
        if t<self.duration*.20: m.twist.linear.x=.12; phase='forward-1'
        elif t<self.duration*.31: m.twist.angular.z=.38; phase='turn-1'
        elif t<self.duration*.56: m.twist.linear.x=.14; m.twist.angular.z=.08; phase='arc-1'
        elif t<self.duration*.68: m.twist.angular.z=-.40; phase='turn-2'
        elif t<self.duration*.90: m.twist.linear.x=.12; m.twist.angular.z=-.06; phase='arc-2'
        self.cmd_pub.publish(m)
        if not self.commands or t-self.commands[-1]['wall_s']>=.9:
            self.commands.append({'wall_s':round(t,3),'phase':phase,'linear_x_m_s':m.twist.linear.x,'angular_z_rad_s':m.twist.angular.z})
        if t>=self.duration:
            self.cmd_pub.publish(TwistStamped()); self.write_outputs(); self.get_logger().info('Capture finished; wrote trajectory, scans, map and metrics'); self.timer.cancel(); rclpy.shutdown()
    def odom_cb(self,msg):
        p=msg.pose.pose.position; q=msg.pose.pose.orientation
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        self.odom.append([stamp,p.x,p.y,p.z,yaw,msg.twist.twist.linear.x,msg.twist.twist.linear.y,msg.twist.twist.angular.z])
    def scan_cb(self,msg):
        now=time.monotonic()
        if now-self.last_scan_wall<.85: return
        self.last_scan_wall=now
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        self.scans.append({'stamp_s':stamp,'frame_id':msg.header.frame_id,'angle_min_rad':msg.angle_min,'angle_increment_rad':msg.angle_increment,'range_min_m':msg.range_min,'range_max_m':msg.range_max,'ranges_m':[float(x) if math.isfinite(x) else None for x in msg.ranges]})
    def map_cb(self,msg):
        now=time.monotonic(); self.grid=np.asarray(msg.data,dtype=np.int8).reshape(msg.info.height,msg.info.width).copy()
        o=msg.info.origin.position
        self.meta={'frame_id':msg.header.frame_id,'width':msg.info.width,'height':msg.info.height,'resolution_m':msg.info.resolution,'origin_m':[o.x,o.y,o.z],'origin_yaw_rad':0.0,'data_encoding':'signed occupancy values: -1 unknown, 0 free, 100 occupied','orientation_quaternion_xyzw':[msg.info.origin.orientation.x,msg.info.origin.orientation.y,msg.info.origin.orientation.z,msg.info.origin.orientation.w]}
        if now-self.last_map_wall>=3.0:
            self.last_map_wall=now; (self.out/'map_snapshots').mkdir(exist_ok=True)
            t=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
            np.savez_compressed(self.out/'map_snapshots'/f'map-{t:010.3f}.npz',grid=self.grid,metadata=json.dumps(self.meta),stamp_s=t)
            self.snapshots.append({'stamp_s':t,'file':f'map_snapshots/map-{t:010.3f}.npz'})
    def tf_cb(self,msg):
        now=time.monotonic()
        if now-self.last_tf_wall<.5:return
        self.last_tf_wall=now
        stamp=msg.transforms[0].header.stamp if msg.transforms else None
        ts=stamp.sec+stamp.nanosec*1e-9 if stamp else 0
        for tr in msg.transforms:
            if (tr.header.frame_id,tr.child_frame_id) in (('odom','base_footprint'),('map','odom')):
                self.tfs.append({'stamp_s':ts,'parent':tr.header.frame_id,'child':tr.child_frame_id,'translation_m':[tr.transform.translation.x,tr.transform.translation.y,tr.transform.translation.z],'rotation_xyzw':[tr.transform.rotation.x,tr.transform.rotation.y,tr.transform.rotation.z,tr.transform.rotation.w]})
    def write_outputs(self):
        out=self.out
        with (out/'odometry.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['stamp_s','x_m','y_m','z_m','yaw_rad','linear_vx_m_s','linear_vy_m_s','angular_vz_rad_s']);w.writerows(self.odom)
        with (out/'commands.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['wall_s','phase','linear_x_m_s','angular_z_rad_s']);w.writeheader();w.writerows(self.commands)
        (out/'laser_scans.json').write_text(json.dumps({'coordinate_frame':'base_scan','angles_unit':'rad','ranges_unit':'m','sampling_note':'one actual full LaserScan retained approximately each second','samples':self.scans},allow_nan=False))
        (out/'tf_samples.json').write_text(json.dumps({'rotation_order':'quaternion XYZW','translation_unit':'m','samples':self.tfs},allow_nan=False))
        metrics={'actual_ros_gazebo_slam_run':True,'execution_device':'CPU simulation; Gazebo rendering/sensors may use local graphics driver, no RTX 5090 used','ros_domain_id':int(os.environ.get('ROS_DOMAIN_ID','0')),'duration_wall_s':round(self.elapsed(),2),'odometry_samples':len(self.odom),'laser_scan_samples':len(self.scans),'tf_samples':len(self.tfs),'map_snapshots':len(self.snapshots),'cmd_samples':len(self.commands),'map':self.meta,'map_snapshot_files':[x['file'] for x in self.snapshots],'path_length_m':float(sum(math.hypot(b[1]-a[1],b[2]-a[2]) for a,b in zip(self.odom,self.odom[1:]))),'start_pose':[self.odom[0][1],self.odom[0][2],self.odom[0][4]] if self.odom else None,'end_pose':[self.odom[-1][1],self.odom[-1][2],self.odom[-1][4]] if self.odom else None,'source_files':['world.sdf','configs/mapper.yaml'],'map_service_saved':False}
        if self.grid is not None:
            v,c=np.unique(self.grid,return_counts=True); counts={str(int(k)):int(n) for k,n in zip(v,c)};metrics['occupancy_counts']=counts
            # Map image: unknown gray, free white, occupied charcoal. Flip vertically for image coordinates.
            image=np.full(self.grid.shape,135,dtype=np.uint8);image[self.grid==0]=245;image[self.grid>=50]=25
            Image.fromarray(image[::-1]).save(out/'occupancy-grid.png')
            (out/'occupancy-grid.json').write_text(json.dumps({'metadata':self.meta,'occupancy_counts':counts,'data':self.grid.tolist()}))
        metrics['map_snapshots']=self.snapshots
        (out/'metrics.json').write_text(json.dumps(metrics,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--duration',type=float,default=50.);a=p.parse_args();rclpy.init();n=Capture(a.out,a.duration)
    try:rclpy.spin(n)
    except KeyboardInterrupt:pass
    finally:
        if rclpy.ok():n.write_outputs();rclpy.shutdown()
        n.destroy_node()
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Submit one Cartesian pose goal to the MoveIt MoveGroup action and save its plan/result."""
import argparse, json, time
from pathlib import Path
import rclpy
from rclpy.action import ActionClient
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, PositionConstraint, OrientationConstraint, BoundingVolume, PlanningOptions
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose, PoseStamped


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--x',type=float,default=.42); ap.add_argument('--y',type=float,default=.18); ap.add_argument('--z',type=float,default=.42)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    rclpy.init(); node=rclpy.create_node('portfolio_moveit_pose_goal')
    client=ActionClient(node,MoveGroup,'/move_action')
    if not client.wait_for_server(timeout_sec=60): raise RuntimeError('MoveGroup action server did not become available')
    goal=MoveGroup.Goal(); req=goal.request
    req.group_name='panda_arm'; req.num_planning_attempts=5; req.allowed_planning_time=8.0
    req.max_velocity_scaling_factor=.2; req.max_acceleration_scaling_factor=.2
    req.workspace_parameters.header.frame_id='panda_link0'
    req.workspace_parameters.min_corner.x=-.9; req.workspace_parameters.min_corner.y=-.9; req.workspace_parameters.min_corner.z=-.05
    req.workspace_parameters.max_corner.x=.9; req.workspace_parameters.max_corner.y=.9; req.workspace_parameters.max_corner.z=1.3
    c=Constraints(); c.name='panda_link8_pose_goal'
    pc=PositionConstraint(); pc.header.frame_id='panda_link0'; pc.link_name='panda_link8'; pc.weight=1.
    sp=SolidPrimitive(); sp.type=SolidPrimitive.SPHERE; sp.dimensions=[.015]
    pp=Pose(); pp.position.x=a.x; pp.position.y=a.y; pp.position.z=a.z; pp.orientation.w=1.
    bv=BoundingVolume(); bv.primitives=[sp]; bv.primitive_poses=[pp]; pc.constraint_region=bv
    oc=OrientationConstraint(); oc.header.frame_id='panda_link0'; oc.link_name='panda_link8'; oc.orientation=pp.orientation
    oc.absolute_x_axis_tolerance=.08; oc.absolute_y_axis_tolerance=.08; oc.absolute_z_axis_tolerance=.08; oc.weight=1.
    c.position_constraints=[pc]; c.orientation_constraints=[oc]; req.goal_constraints=[c]
    goal.planning_options=PlanningOptions(); goal.planning_options.plan_only=False; goal.planning_options.replan=False
    t0=time.monotonic(); future=client.send_goal_async(goal); rclpy.spin_until_future_complete(node,future,timeout_sec=70)
    gh=future.result()
    if gh is None or not gh.accepted: raise RuntimeError('MoveGroup rejected the pose goal')
    result_future=gh.get_result_async(); rclpy.spin_until_future_complete(node,result_future,timeout_sec=100)
    wrapped=result_future.result()
    if wrapped is None: raise RuntimeError('MoveGroup action result timed out')
    res=wrapped.result; traj=res.planned_trajectory.joint_trajectory
    rows=[]
    for pt in traj.points:
        rows.append({'time_s':pt.time_from_start.sec+pt.time_from_start.nanosec*1e-9,'positions_rad':list(pt.positions),'velocities_rad_s':list(pt.velocities),'accelerations_rad_s2':list(pt.accelerations)})
    result={'actual_moveit_action':True,'action':'/move_action','planning_group':'panda_arm','end_effector_link':'panda_link8','target_pose_m_rad':{'position_xyz_m':[a.x,a.y,a.z],'orientation_xyzw':[0,0,0,1]},'moveit_error_code':res.error_code.val,'success':res.error_code.val==1,'planning_time_s':res.planning_time,'wall_time_s':time.monotonic()-t0,'trajectory_joint_names':traj.joint_names,'trajectory_point_count':len(rows),'trajectory':rows,'execution_mode':'MoveIt2 mock_components demo; simulated controller execution, no physical robot'}
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    with (a.out/'trajectory.csv').open('w') as f:
        import csv
        w=csv.writer(f); w.writerow(['time_s',*traj.joint_names]);
        for row in rows:w.writerow([row['time_s'],*row['positions_rad']])
    print(json.dumps({k:v for k,v in result.items() if k!='trajectory'},indent=2))
    node.destroy_node(); rclpy.shutdown()
    if not result['success']: raise SystemExit(2)
if __name__=='__main__': main()

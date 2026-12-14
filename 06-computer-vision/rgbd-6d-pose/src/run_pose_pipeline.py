#!/usr/bin/env python3
"""Reconstruct semantic RGB-D point clouds and estimate planar object poses."""
from __future__ import annotations
import argparse, ast, csv, json, math
from pathlib import Path
import numpy as np
from PIL import Image
import open3d as o3d
import cv2

CAMERA=np.array([2.8,-3.9,3.25],dtype=float)
LOOK=np.array([0.0,0.0,0.15],dtype=float)
CLASS_SIZE={'cube':0.55,'sphere':0.55,'cylinder':0.55}
COLORS={'cube':(240,4,111,255),'sphere':(27,186,239,255),'cylinder':(33,243,3,255)}

def yaw_error_modulo(a:float,b:float,period:float=math.pi/2)->float:
    return abs((a-b+period/2)%period-period/2)

def fit_sphere_center(points:np.ndarray)->np.ndarray:
    if len(points)>20000:
        ids=np.linspace(0,len(points)-1,20000,dtype=int); points=points[ids]
    A=np.column_stack((2*points,np.ones(len(points))))
    b=np.einsum('ij,ij->i',points,points)
    coeff,*_=np.linalg.lstsq(A,b,rcond=None)
    return coeff[:3]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',type=Path,required=True)
    ap.add_argument('--run-dir',type=Path,required=True)
    a=ap.parse_args(); dataset=a.dataset.resolve(); run=a.run_dir.resolve()
    if run.exists():raise FileExistsError(f'Run directory exists; choose a fresh path: {run}')
    run.mkdir(parents=True); (run/'pointclouds').mkdir()
    meta=json.load(open(dataset/'manifest.json')); w,h=meta['resolution']; captures=meta['captures']
    sphere= captures[0]['poses']['sphere']; radius=CLASS_SIZE['sphere']/2
    boxes=np.load(dataset/'bounding_box_2d_tight_0000.npy')
    labels=json.load(open(dataset/'bounding_box_2d_tight_labels_0000.json'))
    sid=next(int(k) for k,v in labels.items() if v['class']=='sphere')
    box=next(row for row in boxes if int(row['semanticId'])==sid)
    observed_width=float(box['x_max']-box['x_min'])
    distance=float(np.linalg.norm(np.array(sphere['position_m'])-CAMERA))
    fx=observed_width*math.sqrt(distance*distance-radius*radius)/(2*radius)
    fy=fx; cx=(w-1)/2; cy=(h-1)/2
    forward=LOOK-CAMERA; forward/=np.linalg.norm(forward)
    right=np.cross(forward,np.array([0.,0.,1.])); right/=np.linalg.norm(right)
    up=np.cross(right,forward); up/=np.linalg.norm(up)
    down=-up
    # Open3D depth-image convention: +x right, +y down, +z forward.
    R=np.column_stack((right,down,forward))
    intrinsic=o3d.camera.PinholeCameraIntrinsic(w,h,fx,fy,cx,cy)
    yy,xx=np.indices((h,w),dtype=np.float32)
    norm=np.sqrt(((xx-cx)/fx)**2+((yy-cy)/fy)**2+1.0)
    records=[]; frame1_cloud=None; frame1_rgb=None
    for fi,capture in enumerate(captures):
        rgb_rgba=np.asarray(Image.open(dataset/f'rgb_{fi:04d}.png').convert('RGBA'))
        seg=np.asarray(Image.open(dataset/f'semantic_segmentation_{fi:04d}.png').convert('RGBA'))
        radial=np.load(dataset/f'distance_to_camera_{fi:04d}.npy').astype(np.float32,copy=False)
        rgb=np.ascontiguousarray(rgb_rgba[:,:,:3])
        frame_points=[]; frame_colors=[]
        for name in ('cube','sphere','cylinder'):
            mask=np.all(seg==np.asarray(COLORS[name],dtype=np.uint8),axis=2)
            valid=mask & np.isfinite(radial) & (radial>0)
            axial=np.zeros((h,w),dtype=np.float32)
            axial[valid]=radial[valid]/norm[valid]
            rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(rgb),o3d.geometry.Image(np.ascontiguousarray(axial)),
                depth_scale=1.0,depth_trunc=30.0,convert_rgb_to_intensity=False)
            pcd=o3d.geometry.PointCloud.create_from_rgbd_image(rgbd,intrinsic)
            cam_points=np.asarray(pcd.points)
            colors=np.asarray(pcd.colors)
            if len(cam_points)<20:
                records.append({'frame':fi,'object':name,'valid_depth_pixels':int(valid.sum()),'point_count':len(cam_points),'estimate_valid':False})
                continue
            world_points=cam_points@R.T+CAMERA
            cloud=o3d.geometry.PointCloud()
            cloud.points=o3d.utility.Vector3dVector(world_points)
            cloud.colors=o3d.utility.Vector3dVector(colors)
            frame_points.append(world_points);frame_colors.append(colors)
            gt=np.asarray(capture['poses'][name]['position_m'],dtype=float)
            if name=='sphere':
                est=fit_sphere_center(world_points)
            else:
                top_cut=np.percentile(world_points[:,2],85)
                top_points=world_points[world_points[:,2]>=top_cut]
                try: obb_center=np.asarray(cloud.get_oriented_bounding_box(robust=True).center)
                except Exception: obb_center=np.median(world_points,axis=0)
                est=np.array([obb_center[0],obb_center[1],CLASS_SIZE[name]/2])
            err=float(np.linalg.norm(est-gt)); horiz=float(np.linalg.norm((est-gt)[:2]))
            row={'frame':fi,'object':name,'valid_depth_pixels':int(valid.sum()),'point_count':int(len(world_points)),
                 'estimate_valid':True,'ground_truth_xyz_m':gt.tolist(),'estimated_xyz_m':est.tolist(),
                 'position_error_m':err,'horizontal_error_m':horiz,'source_yaw_deg':float(capture['poses'][name]['yaw_deg'])}
            if name=='cube':
                corners=cv2.minAreaRect(top_points[:,:2].astype(np.float32).reshape(-1,1,2))
                est_yaw=math.radians(float(corners[2]))
                gt_yaw=math.radians(float(capture['poses'][name]['yaw_deg']))
                row.update({'estimated_yaw_rad':est_yaw,'ground_truth_yaw_rad':gt_yaw,
                            'yaw_error_mod_90_deg':math.degrees(yaw_error_modulo(est_yaw,gt_yaw))})
            if fi>=1:records.append(row)
        if fi==1 and frame_points:
            frame1_cloud=np.vstack(frame_points); frame1_rgb=np.vstack(frame_colors)
    if frame1_cloud is not None:
        combined=o3d.geometry.PointCloud(); combined.points=o3d.utility.Vector3dVector(frame1_cloud); combined.colors=o3d.utility.Vector3dVector(frame1_rgb)
        o3d.io.write_point_cloud(str(run/'pointclouds/frame_0001.ply'),combined,write_ascii=False,compressed=True)
    valid=[r for r in records if r.get('estimate_valid')]
    pos=np.asarray([r['position_error_m'] for r in valid],dtype=float)
    cube_yaw=[r['yaw_error_mod_90_deg'] for r in valid if r['object']=='cube']
    metrics={'source_project':'03-isaac-sim-lab/synthetic-data','source_run':'gmu-04-pathtrace','dataset_capture_count':len(captures),
      'calibration_frame':0,'evaluation_frames':list(range(1,len(captures))),'evaluated_object_count':len(valid),
      'camera':{'position_world_m':CAMERA.tolist(),'look_at_world_m':LOOK.tolist(),'frame':'world Z-up; camera x-right y-down z-forward',
                'intrinsics_estimated':{'fx_px':fx,'fy_px':fy,'cx_px':cx,'cy_px':cy},
                'calibration':'Frame-0 known 0.55 m sphere diameter, center distance and tight 2D box; principal point assumed centered; square pixels assumed.'},
      'depth':{'source':'distance_to_camera','representation':'radial distance from camera center','unit':'m','converted_to':'axial pinhole depth'},
      'pose_scope':'Planar tabletop pose; roll and pitch are constrained to zero by the source scene. Cube yaw is evaluated modulo 90 degrees; sphere/cylinder yaw is not observable.',
      'position_error_m':{'mean':float(pos.mean()) if len(pos) else None,'median':float(np.median(pos)) if len(pos) else None,'p90':float(np.percentile(pos,90)) if len(pos) else None},
      'cube_yaw_error_mod_90_deg':{'mean':float(np.mean(cube_yaw)) if cube_yaw else None,'median':float(np.median(cube_yaw)) if cube_yaw else None},
      'per_object':{name:{'count':sum(r['object']==name for r in valid),'mean_position_error_m':float(np.mean([r['position_error_m'] for r in valid if r['object']==name])) if any(r['object']==name for r in valid) else None} for name in ('cube','sphere','cylinder')},
      'actual_pointcloud_export':'pointclouds/frame_0001.ply','coordinate_unit':'m','time_unit':'not applicable; source frames are randomized still captures, not a temporal sequence.',
      'execution_device':'CPU; Open3D geometry only','limitations':['Approximate camera intrinsics calibrated from one known-size sphere; source capture did not save a calibration matrix.','Only frames 1-11 are scored; frame 0 is reserved for focal-length calibration.','Simple primitives and one fixed viewpoint; planar roll/pitch are constrained.','PCA yaw for a symmetric cube is evaluated modulo 90 degrees.']}
    (run/'pose-estimates.json').write_text(json.dumps(records,indent=2)+'\n')
    (run/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    with (run/'pose-estimates.csv').open('w',newline='') as f:
        fields=['frame','object','valid_depth_pixels','point_count','estimate_valid','ground_truth_xyz_m','estimated_xyz_m','position_error_m','horizontal_error_m','source_yaw_deg','estimated_yaw_rad','ground_truth_yaw_rad','yaw_error_mod_90_deg']
        wri=csv.DictWriter(f,fieldnames=fields);wri.writeheader();wri.writerows(records)
    print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()

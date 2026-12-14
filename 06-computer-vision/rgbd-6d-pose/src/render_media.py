#!/usr/bin/env python3
"""Render website evidence cards directly from the preserved RGB-D run."""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import open3d as o3d

ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser()
ap.add_argument('--run-dir',type=Path,default=ROOT/'results/gmu-cpu-run-04')
ap.add_argument('--dataset',type=Path,default=ROOT/'../../03-isaac-sim-lab/synthetic-data/results/runs/gmu-04-pathtrace/dataset')
args=ap.parse_args(); run=args.run_dir.resolve(); ds=args.dataset.resolve(); media=ROOT/'media'
for d in [media/'screenshots',media/'thumbnails',media/'charts']: d.mkdir(parents=True,exist_ok=True)
metrics=json.load(open(run/'metrics.json')); records=json.load(open(run/'pose-estimates.json'))
rgb=np.asarray(Image.open(ds/'rgb_0001.png').convert('RGB'))
seg=np.asarray(Image.open(ds/'semantic_segmentation_0001.png').convert('RGBA'))
depth=np.load(ds/'distance_to_camera_0001.npy')
pcd=o3d.io.read_point_cloud(str(run/'pointclouds/frame_0001.ply'))
pts=np.asarray(pcd.points); cols=np.asarray(pcd.colors)
class_rgb={'cube':(240,4,111),'sphere':(27,186,239),'cylinder':(33,243,3)}
class_colors={'cube':'#f00c70','sphere':'#1bbaef','cylinder':'#21f303'}
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#eef4ff','axes.labelcolor':'#c7d4ed','xtick.color':'#aebbd3','ytick.color':'#aebbd3','axes.edgecolor':'#33415e','figure.facecolor':'#0b1020','axes.facecolor':'#141c30','savefig.facecolor':'#0b1020'})
captions=[]
def make(title,sub):
    f=plt.figure(figsize=(19.2,10.8),dpi=100)
    f.text(.05,.955,'ROBOTICS & AI  /  COMPUTER VISION',color='#49d6d0',fontsize=18,weight='bold')
    f.text(.05,.90,title,color='#eef4ff',fontsize=30,weight='bold')
    f.text(.05,.855,sub,color='#9aabc7',fontsize=15)
    f.text(.05,.025,'Isaac Sim Replicator • 12 randomized still captures • CPU point-cloud processing',color='#9aabc7',fontsize=11)
    f.text(.91,.025,'RUN 04',color='#49d6d0',fontsize=11,weight='bold')
    return f
def save(f,name,caption):
    path=media/'screenshots'/name
    f.savefig(path,dpi=100,bbox_inches=None); plt.close(f)
    im=Image.open(path).convert('RGB')
    im.save(path.with_suffix('.webp'),'WEBP',quality=88,method=6)
    im.resize((480,270),Image.Resampling.LANCZOS).save(media/'thumbnails'/path.with_suffix('.webp').name,'WEBP',quality=82,method=6)
    captions.append({'png':f'media/screenshots/{name}','webp':f'media/screenshots/{path.with_suffix(".webp").name}','thumbnail':f'media/thumbnails/{path.with_suffix(".webp").name}','caption':caption})
def text_panel(ax,rows):
    ax.axis('off')
    for i,(key,val) in enumerate(rows):
        y=.92-i*.125
        ax.text(.01,y,key,transform=ax.transAxes,color='#49d6d0',fontsize=14,weight='bold',va='top')
        ax.text(.29,y,val,transform=ax.transAxes,color='#eef4ff',fontsize=13,va='top',wrap=True)

# 01 RGB scene and calibration.
f=make('RGB-D scene and camera calibration','Frame 0 calibrates focal length; frames 1–11 are held out for pose evaluation.')
ax=f.add_axes([.05,.12,.59,.68]); ax.imshow(rgb); ax.set_title('Actual rendered RGB frame 0001',loc='left',fontsize=16,color='#eef4ff'); ax.axis('off')
fx=metrics['camera']['intrinsics_estimated']['fx_px']
ax=f.add_axes([.68,.18,.28,.60]); text_panel(ax,[('Dataset','12 captures • 1280×720'),('Input modes','RGB • radial range • semantic RGBA'),('Camera fx/fy',f'{fx:.1f} / {fx:.1f} px'),('Principal point','(639.5, 359.5) px'),('Pose labels','Cube • sphere • cylinder'),('Held-out set','11 frames • 33 objects'),('Execution','Open3D geometry • CPU only')])
save(f,'01-rgbd-scene-calibration.png','Actual RGB capture with the estimated camera intrinsics and source dataset dimensions.')

# 02 Semantic masks over the corresponding RGB.
f=make('Semantic instances isolate each object','Saved semantic RGBA masks select class pixels before depth unprojection.')
mix=rgb.astype(np.float32)/255; maskall=np.zeros(seg.shape[:2],dtype=bool)
for name,c in class_rgb.items():
    m=np.all(seg==np.array([*c,255],dtype=np.uint8),axis=2); maskall|=m; mix[m]=.45*mix[m]+.55*np.array(c)/255
ax=f.add_axes([.06,.13,.62,.65]); ax.imshow(mix); ax.axis('off'); ax.set_title(f'Overlay • {int(maskall.sum()):,} labeled pixels',loc='left',fontsize=16,color='#eef4ff')
ax=f.add_axes([.72,.22,.22,.50]); ax.axis('off')
for i,(name,c) in enumerate(class_rgb.items()):
    ax.add_patch(plt.Rectangle((.02,.80-i*.19),.12,.09,color=np.array(c)/255,transform=ax.transAxes)); ax.text(.22,.80-i*.19,name.title(),transform=ax.transAxes,fontsize=18,color='#eef4ff',va='bottom')
ax.text(.02,.12,'Colors match the source\nannotation labels.',transform=ax.transAxes,fontsize=14,color='#9aabc7')
save(f,'02-semantic-instance-masks.png','Semantic mask overlay from the actual RGB-D frame, with the original class colors.')

# 03 Radial depth and reconstructed 3D points.
f=make('Range image becomes a metric point cloud','The source stores radial range; the pipeline converts it to pinhole axial depth first.')
ax=f.add_axes([.05,.20,.42,.56]); valid=np.isfinite(depth)&(depth<12); v=depth.copy(); v[~valid]=np.nan
lo,hi=np.nanpercentile(v,[2,98]); im=ax.imshow(v,cmap='turbo',vmin=lo,vmax=hi); ax.axis('off'); ax.set_title('distance_to_camera • meters',loc='left',fontsize=15,color='#eef4ff'); f.colorbar(im,ax=ax,fraction=.046,pad=.02)
ax=f.add_axes([.53,.14,.42,.65],projection='3d'); stride=max(1,len(pts)//18000); q=pts[::stride]; c=cols[::stride]
ax.scatter(q[:,0],q[:,1],q[:,2],c=c,s=1.2,depthshade=False); ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)'); ax.view_init(elev=24,azim=-58); ax.set_title(f'Open3D PLY • {len(pts):,} points',color='#eef4ff',fontsize=15)
save(f,'03-radial-depth-point-cloud.png','Measured radial range and the RGB-colored Open3D point cloud from held-out frame 1.')

# 04 Held-out object centers compared with the source pose labels.
f=make('Held-out object center estimates','Sphere centers use a least-squares fit; cube and cylinder use OBB with known tabletop height.')
ax=f.add_axes([.08,.20,.49,.60])
for name,color in class_colors.items():
    rs=[r for r in records if r['object']==name and r.get('estimate_valid')]
    gt=np.array([r['ground_truth_xyz_m'][:2] for r in rs]); est=np.array([r['estimated_xyz_m'][:2] for r in rs])
    ax.scatter(gt[:,0],gt[:,1],c=color,marker='o',s=42,label=f'{name}: GT'); ax.scatter(est[:,0],est[:,1],c=color,marker='x',s=48,label=f'{name}: estimate')
    for a,b in zip(gt,est): ax.plot([a[0],b[0]],[a[1],b[1]],color=color,alpha=.25,lw=1)
ax.set_xlabel('World X (m)'); ax.set_ylabel('World Y (m)'); ax.grid(alpha=.2); ax.legend(fontsize=9,ncol=2,loc='upper left')
ax=f.add_axes([.67,.22,.26,.56]); names=list(metrics['per_object']); vals=[metrics['per_object'][n]['mean_position_error_m']*100 for n in names]
bars=ax.bar(names,vals,color=[class_colors[n] for n in names]); ax.set_ylabel('Mean center error (cm)'); ax.grid(axis='y',alpha=.2); ax.bar_label(bars,fmt='%.1f cm',padding=4,color='#eef4ff'); ax.set_ylim(0,max(vals)*1.4)
f.text(.67,.14,f"33 held-out objects: mean {metrics['position_error_m']['mean']*100:.1f} cm • median {metrics['position_error_m']['median']*100:.1f} cm • p90 {metrics['position_error_m']['p90']*100:.1f} cm",fontsize=11,color='#9aabc7')
save(f,'04-heldout-center-errors.png','Ground-truth and estimated XY centers for all 33 held-out objects, with per-class mean error.')

# 05 Cube yaw, modulo 90 degrees for square symmetry.
f=make('Cube yaw is observable modulo 90°','A minimum-area rectangle on the visible top points estimates yaw; square symmetry makes quarter-turns equivalent.')
cubes=sorted([r for r in records if r['object']=='cube' and 'yaw_error_mod_90_deg' in r],key=lambda r:r['frame']); fr=[r['frame'] for r in cubes]
canon=lambda a:((np.asarray(a)+45)%90)-45
gt=canon([np.degrees(r['ground_truth_yaw_rad']) for r in cubes]); est=canon([np.degrees(r['estimated_yaw_rad']) for r in cubes]); errs=[r['yaw_error_mod_90_deg'] for r in cubes]
ax=f.add_axes([.09,.24,.58,.52]); ax.plot(fr,gt,'o-',color='#49d6d0',label='Ground truth'); ax.plot(fr,est,'x--',color='#f4bd50',label='Point-cloud estimate'); ax.set_xlabel('Held-out frame'); ax.set_ylabel('Canonical yaw (deg)'); ax.set_xticks(fr); ax.grid(alpha=.2); ax.legend()
ax=f.add_axes([.74,.24,.19,.52]); bars=ax.bar(['Mean','Median','Max'],[np.mean(errs),np.median(errs),np.max(errs)],color=['#49d6d0','#6c9dff','#f4bd50']); ax.set_ylabel('Modulo-90° error'); ax.grid(axis='y',alpha=.2); ax.bar_label(bars,fmt='%.2f°',padding=3,color='#eef4ff'); ax.set_ylim(0,max(errs)*1.45)
save(f,'05-cube-yaw-validation.png','Cube yaw estimate compared with saved labels on held-out frames, using symmetry-aware error.')

# 06 Reproducibility and honest scope.
f=make('Reproducible RGB-D pose pipeline','CPU-only processing • Run 04 is the accepted fit; earlier configurations remain preserved.')
ax=f.add_axes([.08,.20,.84,.64]); text_panel(ax,[('Source','Isaac Sim Replicator • gmu-04-pathtrace'),('Calibration','Frame 0 • known 0.55 m sphere'),('Evaluation','Frames 1–11 • 33 object estimates'),('Position error',f"mean {metrics['position_error_m']['mean']:.3f} m • median {metrics['position_error_m']['median']:.3f} m"),('Cube yaw',f"mean {metrics['cube_yaw_error_mod_90_deg']['mean']:.2f}° modulo 90°"),('Depth units','Meters • radial input converted to axial Z'),('Output','pointclouds/frame_0001.ply • RGB colored'),('Pose scope','Tabletop planar pose; roll/pitch constrained')])
save(f,'06-run-summary-and-limitations.png','Measured run summary, split, output file, coordinate units and constrained pose scope.')

# Chart files are the same actual-result figures in standalone form.
for name,src in [('position-error-by-class.png','04-heldout-center-errors.png'),('cube-yaw-error.png','05-cube-yaw-validation.png'),('depth-point-cloud.png','03-radial-depth-point-cloud.png')]:
    image=Image.open(media/'screenshots'/src); image.save(media/'charts'/name); image.save(media/'charts'/name.replace('.png','.webp'),'WEBP',quality=88,method=6)
(media/'screenshot-captions.json').write_text(json.dumps(captions,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'screenshots':len(captions),'dimensions':[Image.open(media/'screenshots'/x['png'].split('/')[-1]).size for x in captions],'point_count':len(pts)},indent=2))

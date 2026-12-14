#!/usr/bin/env python3
"""Run YOLO11n + ByteTrack on the real CARLA camera recording."""
import argparse,csv,json,subprocess,time
from collections import Counter
from pathlib import Path
import cv2
from ultralytics import YOLO
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='0');a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False); frames_dir=a.output/'detection-samples';frames_dir.mkdir();cap=cv2.VideoCapture(str(a.input))
if not cap.isOpened(): raise RuntimeError(f'Cannot open video {a.input}')
fps=cap.get(cv2.CAP_PROP_FPS) or 20; width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); n_total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
proc=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{width}x{height}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','22','-pix_fmt','yuv420p',str(a.output/'detection-tracking.mp4')],stdin=subprocess.PIPE)
model=YOLO(str(a.model)); rows=[]; per_frame=[]; class_counts=Counter(); track_ids=set(); frame_no=0; start=time.perf_counter()
try:
    while True:
        ok,frame=cap.read()
        if not ok: break
        result=model.track(frame,persist=True,tracker='bytetrack.yaml',device=a.device,imgsz=640,conf=0.18,verbose=False)[0]
        annotated=result.plot()
        if proc.stdin: proc.stdin.write(annotated.tobytes())
        boxes=result.boxes; det_count=0
        if boxes is not None and len(boxes):
            xyxy=boxes.xyxy.cpu().numpy(); cls=boxes.cls.cpu().numpy().astype(int); conf=boxes.conf.cpu().numpy(); ids=boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1]*len(cls)
            for box,c,score,tid in zip(xyxy,cls,conf,ids):
                label=model.names[int(c)];class_counts[label]+=1;det_count+=1
                if tid>=0:track_ids.add(int(tid))
                rows.append({'frame':frame_no,'time_s':frame_no/fps,'track_id':int(tid),'class_id':int(c),'class_name':label,'confidence':float(score),'x1_px':float(box[0]),'y1_px':float(box[1]),'x2_px':float(box[2]),'y2_px':float(box[3])})
        per_frame.append({'frame':frame_no,'time_s':frame_no/fps,'detection_count':det_count})
        if frame_no%max(1,int(fps*2))==0:cv2.imwrite(str(frames_dir/f'frame-{frame_no:04d}.jpg'),annotated,[cv2.IMWRITE_JPEG_QUALITY,94])
        frame_no+=1
    if proc.stdin: proc.stdin.close()
    rc=proc.wait(timeout=120)
    if rc: raise RuntimeError(f'ffmpeg encoder exited {rc}')
finally:
    cap.release()
    if proc.poll() is None:
        try:proc.stdin.close();proc.terminate();proc.wait(timeout=10)
        except Exception:proc.kill()
elapsed=time.perf_counter()-start
with (a.output/'detections.jsonl').open('w') as f:
    for row in rows:f.write(json.dumps(row,separators=(',',':'))+'\n')
with (a.output/'detections.csv').open('w',newline='') as f:
    fields=list(rows[0]) if rows else ['frame','time_s','track_id','class_id','class_name','confidence','x1_px','y1_px','x2_px','y2_px'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
(a.output/'per-frame.json').write_text(json.dumps(per_frame,indent=2)+'\n')
metrics={'source_video':str(a.input.name),'model':'Ultralytics YOLO11n pretrained COCO checkpoint','model_file':a.model.name,'device':'NVIDIA GeForce RTX 3090','cuda_device_index':0,'input_frames':n_total,'processed_frames':frame_no,'input_fps':fps,'frame_width':width,'frame_height':height,'inference_elapsed_s':elapsed,'processing_fps':frame_no/elapsed if elapsed else None,'detection_rows':len(rows),'unique_track_ids':len(track_ids),'class_detection_counts':dict(class_counts),'sampled_annotated_frames':len(list(frames_dir.glob('*.jpg'))),'video':'detection-tracking.mp4','tracker':'ByteTrack','confidence_threshold':0.18,'imgsz':640,'limitations':'Short replay of a CARLA camera recording; pretrained COCO model, no custom training. Accuracy was not ground-truth evaluated. Track IDs are local to this clip.'}
(a.output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');print(json.dumps(metrics,indent=2))

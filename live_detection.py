import os
import sys
import time
import cv2
import torch
from ultralytics import YOLO

MODEL_PATH=r"C:\Drone_Project\models\forest_yolo11x_stage1\weights\best.pt"
RTSP_URL="rtsp://192.168.144.119:554/stream"
OUTPUT_VIDEO=r"C:\Drone_Project\recordings\live_rtsp_output.mp4"
PERSON_CONF=0.35
VEHICLE_CONF=0.40
IMAGE_SIZE=640
TRACKER_FILE="bytetrack.yaml"
SHOW_LIVE=True

def run_rtsp_detection():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    model=YOLO(MODEL_PATH)
    writer=None
    confirmed={}
    start=time.time()
    frames=0
    while True:
        try:
            results=model.track(source=RTSP_URL,stream=True,persist=True,tracker=TRACKER_FILE,imgsz=IMAGE_SIZE,conf=0.25,iou=0.45,device=0,verbose=False)
            for r in results:
                frame=r.orig_img
                if frame is None: continue
                frames+=1
                disp=frame.copy()
                if writer is None:
                    h,w=disp.shape[:2]
                    os.makedirs(os.path.dirname(OUTPUT_VIDEO),exist_ok=True)
                    writer=cv2.VideoWriter(OUTPUT_VIDEO,cv2.VideoWriter_fourcc(*"mp4v"),20,(w,h))
                fps=frames/max(time.time()-start,1e-6)
                cv2.putText(disp,f"FPS:{fps:.1f}",(20,35),0,1,(0,255,0),2)
                if r.boxes is not None and r.boxes.id is not None:
                    ids=r.boxes.id.cpu().numpy().astype(int)
                    clss=r.boxes.cls.cpu().numpy().astype(int)
                    confs=r.boxes.conf.cpu().numpy()
                    boxes=r.boxes.xyxy.cpu().numpy().astype(int)
                    for tid,cid,cf,box in zip(ids,clss,confs,boxes):
                        name=model.names[cid]
                        if name=="pedestrian" and cf<PERSON_CONF: continue
                        if name in ["car","van","truck","bus"] and cf<VEHICLE_CONF: continue
                        x1,y1,x2,y2=box
                        w=x2-x1;h=y2-y1
                        if w<=0 or h<=0: continue
                        ratio=w/h
                        if name=="pedestrian" and (ratio<0.2 or ratio>6): continue
                        if name in ["car","van","truck","bus"] and (ratio<0.3 or ratio>8): continue
                        confirmed[tid]=confirmed.get(tid,0)+1
                        if confirmed[tid]<3: continue
                        color=(255,0,0) if name=="pedestrian" else (0,255,0)
                        cv2.rectangle(disp,(x1,y1),(x2,y2),color,2)
                        cv2.putText(disp,f"{name} ID:{tid} {cf:.2f}",(x1,max(20,y1-10)),0,0.6,color,2)
                writer.write(disp)
                if SHOW_LIVE:
                    cv2.imshow("YOLO11x Live RTSP",cv2.resize(disp,(1280,720)))
                    if cv2.waitKey(1)&0xFF==ord('q'):
                        raise KeyboardInterrupt
        except KeyboardInterrupt:
            break
        except Exception as e:
            print("Reconnect:",e)
            time.sleep(2)
    if writer: writer.release()
    cv2.destroyAllWindows()

if __name__=="__main__":
    run_rtsp_detection()

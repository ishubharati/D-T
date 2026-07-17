# Production YOLO11x Forest Training Script
# See conversation for details.

import os, sys, torch
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

DATA_YAML=r"C:\Users\User\Downloads\Master_Forest_Dataset\Master_Forest_Dataset\resplit\data.yaml"
PROJECT_DIR=r"C:\Drone_Project\models"
RUN_NAME="forest_yolo11x_stage1"
HF_REPO="erbayat/yolov11x-visdrone"
HF_FILE="yolo11x-visdrone.pt"

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected.")
    print(torch.cuda.get_device_name(0))
    weights=hf_hub_download(repo_id=HF_REPO,filename=HF_FILE)
    model=YOLO(weights)
    model.train(
        data=DATA_YAML,
        epochs=40,
        patience=10,
        imgsz=1088,
        batch=8,
        device=0,
        workers=8,
        cache=True,
        amp=True,
        optimizer="AdamW",
        lr0=1e-4,
        lrf=0.01,
        cos_lr=True,
        freeze=6,
        augment=True,
        mosaic=0.0,
        close_mosaic=10,
        mixup=0.0,
        copy_paste=0.0,
        fliplr=0.5,
        flipud=0.0,
        translate=0.15,
        scale=0.4,
        degrees=5,
        perspective=0.0,
        shear=0.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        val=True,
        plots=True,
        save=True,
        save_period=5,
        seed=42,
        deterministic=True,
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True
    )
    best=os.path.join(PROJECT_DIR,RUN_NAME,"weights","best.pt")
    YOLO(best).val(data=DATA_YAML,split="test",imgsz=1088,batch=8,device=0)

if __name__=="__main__":
    main()

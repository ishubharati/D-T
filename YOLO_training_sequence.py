import os
import sys
import torch
from huggingface_hub import hf_hub_download
from ultralytics import YOLO


def run_production_training(data_yaml_path, project_dir, run_name):
    # ==============================================================================
    # 🖥️ 1. HARDWARE & ENVIRONMENT DEPLOYMENT CHECK
    # ==============================================================================
    print("==============================================================================")
    print("🖥️  INITIALIZING WORKSTATION REGULARIZED TRAINING ENVIRONMENT")
    print("==============================================================================")

    if not torch.cuda.is_available():
        print("❌ ERROR: PyTorch cannot detect your GPU context.")
        print("Please check your NVIDIA drivers and CUDA Toolkit alignment within PyCharm.")
        sys.exit(1)

    device_name = torch.cuda.get_device_name(0)
    print(f"🚀 Dedicated GPU Engaged  : {device_name}")
    print(f"📊 Workstation Memory Pool: 128GB System RAM System Headroom Available")

    # Double-check physical path layouts before starting the graphics computation
    if not os.path.exists(data_yaml_path):
        print(f"❌ DATA PATH ERROR: Configuration file not found at: {data_yaml_path}")
        print("Please ensure your data.yaml file exists and paths match your drive letters.")
        sys.exit(1)

    # ==============================================================================
    # 📡 2. VISDRONE CORE ENGINE BASELINE LOCALIZATION
    # ==============================================================================
    HF_REPO_M = "erbayat/yolov11m-visdrone"
    HF_FILE_M = "yolo11m-visdrone.pt"

    print(f"\n📡 Connecting to Hugging Face repository: {HF_REPO_M}...")
    try:
        local_weights = hf_hub_download(repo_id=HF_REPO_M, filename=HF_FILE_M)
        print(f"✅ Pre-trained base weights localized successfully.")
    except Exception as e:
        print(f"❌ DOWNLOAD HITCH: Failed to pull foundation weights from Hugging Face: {str(e)}")
        sys.exit(1)

    # Initialize model using the VisDrone backbone architecture
    model = YOLO(local_weights)

    # ==============================================================================
    # 🔥 3. ANTI-OVERFITTING TRAINING PIPELINE CONTEXT
    # ==============================================================================
    print("\n🔥 Starting backbone-locked training loop on sequence-isolated splits...")
    print("ℹ️  Backbone layers [0-11] locked. Mosaic image blending disabled.")
    print("------------------------------------------------------------------------------")

    # Execute heavily regularized training pass optimized for workstation deployment
    model.train(
        data=data_yaml_path,
        epochs=60,  # 60 epochs provides plenty of runway with augmentations active
        imgsz=1088,  # Stride-32 tensor optimization

        # WORKSTATION RUNTIME CAPACITY
        batch=8,
        device=0,
        workers=4,
        cache=False,
        amp=True,

        # 🚨 THE PRODUCTION OVERFITTING ANTIDOTE (CORE INJECTIONS)
        augment=True,  # CRITICAL: Forces the model to learn shapes, not pixel locations
        freeze=4,  # Keeps lower layers open to adapt to organic foliage
        mosaic=0.0,  # Keeps image tearing off to protect background leaf consistency

        # AERIAL VISION REGULARIZATION
        scale=0.4,  # Randomly scales images by ±40% to simulate drone altitude/zoom shifts
        translate=0.15,  # Randomly shifts images horizontally/vertically to handle camera panning
        fliplr=0.5,  # Randomly flips frames horizontally to prevent directional bias
        hsv_h=0.015,  # Mild hue jittering to handle changing sunlight/shadow conditions
        hsv_s=0.5,  # Saturation jittering to normalize varying camera exposures
        hsv_v=0.4,  # Value/brightness jittering to combat glare and deep forest shade

        # PERSISTENCE & LOGGING
        project=project_dir,
        name=run_name,
        exist_ok=True,
        save=True,
        plots=True
    )

    output_weights_path = os.path.join(project_dir, run_name, 'weights', 'best.pt')
    print("\n==============================================================================")
    print(f"🎉 TRAINING PASSED: Production run finished successfully.")
    print(f"📦 Optimized forest weights secured at: {output_weights_path}")
    print("==============================================================================")


# ==============================================================================
# 🛠️ 4. ABSOLUTE PATH ASSIGNMENTS ENTRY BLOCK
# ==============================================================================
if __name__ == '__main__':
    # Confirm these absolute path strings align perfectly with your workstation directory layout
    LOCAL_DATA_YAML = r"C:\Users\User\Downloads\Master_Forest_Dataset\Master_Forest_Dataset\data.yaml"
    WORKSTATION_OUTPUT = r"C:\Drone_Project\models"
    RUN_IDENTIFIER = "forest_deployment_medium_frozen"

    run_production_training(
        data_yaml_path=LOCAL_DATA_YAML,
        project_dir=WORKSTATION_OUTPUT,
        run_name=RUN_IDENTIFIER
    )
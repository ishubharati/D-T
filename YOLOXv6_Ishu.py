import os
import sys
import torch
from huggingface_hub import hf_hub_download
from ultralytics import YOLO


def run_workstation_training(data_yaml_path, project_dir, run_name):
    # ==============================================================================
    # 🕵️‍♂️ 1. HARDWARE & ENVIRONMENT DEPLOYMENT LOCK
    # ==============================================================================
    print("🖥️ Initializing Workstation Training Infrastructure...")

    if not torch.cuda.is_available():
        print("❌ ERROR: PyTorch cannot detect your GPU.")
        print("Verify your CUDA toolkit version and NVIDIA drivers inside your PyCharm environment.")
        sys.exit(1)

    device_name = torch.cuda.get_device_name(0)
    print(f"🚀 Hardware Target Locked: {device_name} (12GB VRAM + 128GB System RAM Active)")

    # Verify dataset configuration layout
    if not os.path.exists(data_yaml_path):
        raise FileNotFoundError(f"Dataset data.yaml file missing at target path: {data_yaml_path}")

    # ==============================================================================
    # 📡 2. BASE WEIGHTS LOCALIZATION & BACKBONE LOCKING
    # ==============================================================================
    HF_REPO_M = "erbayat/yolov11m-visdrone"
    HF_FILE_M = "yolo11m-visdrone.pt"

    print(f"\n📡 Down-streaming base VisDrone Medium weights from Hugging Face ({HF_REPO_M})...")
    # This automatically stores weights securely in your local user profile cache directory
    local_weights_m = hf_hub_download(repo_id=HF_REPO_M, filename=HF_FILE_M)
    print(f"✅ Pre-trained feature baseline localized at: {local_weights_m}")

    model = YOLO(local_weights_m)

    # ==============================================================================
    # 🚀 3. ANTIDOTE TRAINING PIPELINE (STOPPING OVERFITTING)
    # ==============================================================================
    print("\n🔥 Commencing regularized fine-tuning pass...")

    results = model.train(
        data=data_yaml_path,
        epochs=30,  # Shortened run: frozen features converge rapidly
        imgsz=1088,  # Fixed multiple of 32 to optimize matrix alignment

        # HARDWARE CAPACITY ALLOCATION
        batch=4,  # Kept at 4 to completely protect the RTX 4070 VRAM from Assigner matrices
        device=0,  # Primary workstation GPU target
        workers=4,  # Maximizing your Xeon processor threads safely (128GB RAM handles it easily)
        cache=False,  # Stream out of your fast local storage dynamically
        amp=True,  # Floating-Point 16 computational acceleration

        # 🚨 THE PRODUCTION STRUCTURAL FIX
        # This parameter locks layers 0 to 11 permanently.
        # It forces the training process to use the rich, generalized VisDrone features
        # for cars and pedestrians, allowing only the top layer heads to learn your forest environment.
        freeze=12,
        mosaic=0.0,

        # LOGGING AND PERSISTENCE
        project=project_dir,
        name=run_name,
        exist_ok=True,
        save=True,
        plots=True  # Outputs your validation metrics curves directly to disk
    )

    print("\n==============================================================================")
    print(f"🎉 SUCCESS: Model training concluded successfully.")
    print(f"📦 Aligned weight assets secured locally within your project directories.")
    print("==============================================================================")


if __name__ == '__main__':
    # Adjust these raw path strings to match the exact absolute folders on your PC
    LOCAL_DATA_YAML = r"C:\Drone_Project\data\Master_Forest_Dataset\data.yaml"
    WORKSTATION_OUTPUT_DIR = r"C:\Drone_Project\models"
    RUN_IDENTIFIER = "tier2_medium_frozen"

    run_workstation_training(
        data_yaml_path=LOCAL_DATA_YAML,
        project_dir=WORKSTATION_OUTPUT_DIR,
        run_name=RUN_IDENTIFIER
    )
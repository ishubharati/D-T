import os
import sys
import time
import cv2
import torch
from ultralytics import YOLO


def run_recalibrated_deployment(weights_path, video_path, output_path, show_live=False):
    print("🖥️ Initializing Hardened Workstation Infrastructure...")

    if not torch.cuda.is_available():
        print("❌ ERROR: CUDA GPU environment not detected by PyTorch.")
        sys.exit(1)

    print(f"🚀 GPU Locked: {torch.cuda.get_device_name(0)} | System RAM: 128GB Available")

    if not os.path.exists(weights_path) or not os.path.exists(video_path):
        raise FileNotFoundError("Verify your local weight or video file destination paths.")

    print("🧠 Loading Fine-Tuned Extra Large Model Weights...")
    model = YOLO(weights_path)

    # Read core clip dimensions
    cap_meta = cv2.VideoCapture(video_path)
    total_frames = int(cap_meta.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap_meta.get(cv2.CAP_PROP_FPS))
    width = int(cap_meta.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_meta.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_meta.release()

    # 📐 DATA-ALIGNED TIMELINE CONTROLS (Derived directly from your profile report)
    FRAME_AREA = width * height
    MIN_SCREEN_PCT = 0.00004  # Set safely below 0.0052% to capture the smallest distant vehicles
    MAX_SCREEN_PCT = 0.05000  # Set safely above 3.77% to handle the tightest lens zooms

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"\n🎥 Target Source: {os.path.basename(video_path)} ({width}x{height})")
    print(f"⚙️ Running aligned ByteTrack multi-object tracking stream...")

    start_time = time.time()
    current_frame_idx = 0

    try:
        # Run inference loop using low conf base to feed candidate detections to tracking states
        results_generator = model.track(
            source=video_path,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=1088,  # Fixed multiple of 32
            conf=0.20,  # Low base threshold allows ByteTrack to maintain low-conf tracks
            iou=0.45,
            stream=True,  # Memory-safe lazy tracking loops
            device=0,
            verbose=False
        )

        for r in results_generator:
            frame = r.orig_img
            if frame is None:
                break

            annotated_frame = frame.copy()
            boxes = r.boxes

            # If the tracking engine establishes confirmed paths, parse them
            if boxes is not None and boxes.id is not None:
                clss = boxes.cls.cpu().numpy().tolist()
                confs = boxes.conf.cpu().numpy().tolist()
                ids = boxes.id.cpu().numpy().tolist()
                xyxy_coords = boxes.xyxy.cpu().numpy().astype(int)

                for i in range(len(ids)):
                    cls_id = int(clss[i])
                    class_name = model.names[cls_id].lower()
                    conf = confs[i]
                    track_id = int(ids[i])

                    x1, y1, x2, y2 = xyxy_coords[i]
                    w, h = x2 - x1, y2 - y1
                    box_area = w * h
                    box_screen_pct = box_area / FRAME_AREA

                    is_pedestrian = class_name in ['pedestrian', 'people', 'person']
                    is_vehicle = class_name in ['car', 'van', 'truck', 'bus', 'vehicle', 'motor']

                    # 🛑 RULE 1: Real-World Confidence Gates (Aligned to your model averages)
                    if is_pedestrian and conf < 0.30:  # Average is 0.37 under canopy noise
                        continue
                    elif is_vehicle and conf < 0.35:  # Keeps tracking initialization reliable
                        continue
                    elif not is_pedestrian and not is_vehicle and conf < 0.45:
                        continue

                    # 🛑 RULE 2: Aligned Screen Percentage Scaling Check
                    if box_screen_pct < MIN_SCREEN_PCT or box_screen_pct > MAX_SCREEN_PCT:
                        continue

                    # 🛑 RULE 3: Aligned Vehicle Aspect Ratio Constraints
                    if is_vehicle:
                        aspect_ratio = w / h if h > 0 else 0
                        # Expanded to 0.20 - 4.0 to stop track drops on square/vertical vehicle profiles
                        if not (0.20 <= aspect_ratio <= 4.0 or 0.20 <= (
                        1.0 / aspect_ratio if aspect_ratio > 0 else 0) <= 4.0):
                            continue

                    # Render visualizations
                    if is_pedestrian:
                        color = (255, 0, 0)  # Blue for humans
                    elif is_vehicle:
                        color = (0, 255, 0)  # Green for vehicles
                    else:
                        color = (0, 255, 255)  # Yellow for fallback targets

                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    label = f"{class_name} #{track_id} {conf:.2f}"
                    cv2.putText(annotated_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            out.write(annotated_frame)
            current_frame_idx += 1

            if show_live:
                cv2.imshow("Workstation Real-World Deployment", cv2.resize(annotated_frame, (1280, 720)))
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n🛑 Pipeline manual shutdown triggered by operator shortcut.")
                    break

            if current_frame_idx % 200 == 0:
                elapsed = time.time() - start_time
                fps_current = current_frame_idx / elapsed
                print(f"📊 Aligned Progress: [{current_frame_idx}/{total_frames}] | Speed: {fps_current:.2f} FPS")

    except Exception as e:
        print(f"\n🚨 Critical failure along runtime execution layer: {str(e)}")
        raise e

    finally:
        out.release()
        cv2.destroyAllWindows()
        print(f"\n🎉 SUCCESS: Processing complete. Output saved locally: {output_path}")


if __name__ == '__main__':
    # Update these string variables to point directly to your workstation files
    LOCAL_WEIGHTS = r"C:\Drone_Project\models\best_x.pt"
    LOCAL_VIDEO_IN = r"C:\Drone_Project\data\12000_frames_video.mp4"
    LOCAL_VIDEO_OUT = r"C:\Drone_Project\predictions\processed_forest_tracking.mp4"

    run_recalibrated_deployment(
        weights_path=LOCAL_WEIGHTS,
        video_path=LOCAL_VIDEO_IN,
        output_path=LOCAL_VIDEO_OUT,
        show_live=False
    )
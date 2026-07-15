import os
import sys
import time
import cv2
import torch
import numpy as np
from ultralytics import YOLO


def run_real_world_pipeline(weights_path, video_path, output_path, show_live=False):
    # ==============================================================================
    # 🕵️‍♂️ 1. INFRASTRUCTURE & RESOURCE INITIALIZATION
    # ==============================================================================
    print("🖥️ Initializing Workstation Infrastructure...")

    if not torch.cuda.is_available():
        print("❌ ERROR: CUDA GPU execution environment not detected by PyTorch.")
        print("Please verify your CUDA toolkit installation in your virtual environment.")
        sys.exit(1)

    device_name = torch.cuda.get_device_name(0)
    print(f"🚀 Hardware Target Locked: {device_name} (Workstation VRAM Ready)")

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Custom weights missing at: {weights_path}")
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Source footage missing at: {video_path}")

    print("🧠 Initializing custom 83.3% mAP Extra Large Drone Brain...")
    model = YOLO(weights_path)

    # Pre-load metadata from video file to construct properties
    cap_meta = cv2.VideoCapture(video_path)
    total_frames = int(cap_meta.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap_meta.get(cv2.CAP_PROP_FPS))
    width = int(cap_meta.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_meta.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_meta.release()  # Release immediately to avoid file access locks

    # 📐 RECALIBRATED REAL-WORLD AERIAL CONTROLS
    FRAME_AREA = width * height
    MIN_SCREEN_PCT = 0.0002  # ~400 pixels minimum: captures distant targets accurately
    MAX_SCREEN_PCT = 0.15  # Upper horizon/terrain crop filter

    # Initialize high-speed local writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"\n🎥 Processing: {os.path.basename(video_path)}")
    print(f"📐 Geometry: {width}x{height} | Total Target Payload: {total_frames} frames")
    print(f"⚙️ Running synchronized ByteTrack stream loop...")

    start_time = time.time()
    current_frame_idx = 0

    try:
        # Generate tracking sequence lazily to protect workstation system memory
        results_generator = model.track(
            source=video_path,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=1088,  # Multiple of 32 eliminates continuous console warnings
            conf=0.25,  # Lower baseline allows tracker to manage low-conf associations
            iou=0.45,
            stream=True,  # Direct generator execution loops
            device=0,
            verbose=False
        )

        for r in results_generator:
            # FIX: Pull the exact frame from the inference object to prevent thread desync
            frame = r.orig_img
            if frame is None:
                break

            annotated_frame = frame.copy()
            boxes = r.boxes

            # Ensure detections and active tracking indexes are populated for this frame
            if boxes is not None and boxes.id is not None:
                # Extract clean arrays to minimize CPU tensor extraction overhead
                clss = boxes.cls.cpu().numpy().tolist()
                confs = boxes.conf.cpu().numpy().tolist()
                ids = boxes.id.cpu().numpy().tolist()

                # FIX: Force strict integer conversion using numpy to avoid type casting crashes
                xyxy_coords = boxes.xyxy.cpu().numpy().astype(int)

                for i in range(len(ids)):
                    cls_id = int(clss[i])
                    class_name = model.names[cls_id].lower()
                    conf = confs[i]
                    track_id = int(ids[i])

                    x1, y1, x2, y2 = xyxy_coords[i]
                    w = x2 - x1
                    h = y2 - y1
                    box_area = w * h
                    box_screen_pct = box_area / FRAME_AREA

                    is_pedestrian = class_name in ['pedestrian', 'people', 'person']
                    is_vehicle = class_name in ['car', 'van', 'truck', 'bus', 'vehicle', 'motor']

                    # 🛑 RULE 1: Class-Specific Confidence Thresholds (Optimized for High Altitude)
                    if is_pedestrian and conf < 0.40:  # Adjusted to let distant pedestrians pass
                        continue
                    elif is_vehicle and conf < 0.35:  # Adjusted for reliable tracking initialization
                        continue
                    elif not is_pedestrian and not is_vehicle and conf < 0.45:
                        continue

                    # 🛑 RULE 2: Zoom Normalisation Screen Percentage Check
                    if box_screen_pct < MIN_SCREEN_PCT or box_screen_pct > MAX_SCREEN_PCT:
                        continue

                    # 🛑 RULE 3: Vehicle Aspect Ratio Constraints
                    if is_vehicle:
                        aspect_ratio = w / h if h > 0 else 0
                        # FIX: Adjusted lower bound down to 0.7 to handle vertical look-angle vehicles
                        if not (0.7 <= aspect_ratio <= 4.0 or 0.7 <= (
                        1.0 / aspect_ratio if aspect_ratio > 0 else 0) <= 4.0):
                            continue

                    # Render custom targeted bounding overlays
                    if is_pedestrian:
                        color = (255, 0, 0)  # Blue
                    elif is_vehicle:
                        color = (0, 255, 0)  # Green
                    else:
                        color = (0, 255, 255)  # Yellow

                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    label = f"{class_name} #{track_id} {conf:.2f}"
                    cv2.putText(annotated_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Write out processed array array
            out.write(annotated_frame)
            current_frame_idx += 1

            # Handle visualization updates
            if show_live:
                cv2.imshow("Workstation Real-World Tracking Pipeline", cv2.resize(annotated_frame, (1280, 720)))
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n🛑 Pipeline manual shutdown triggered by operator input.")
                    break

            # Metrics and telemetry updates
            if current_frame_idx % 200 == 0:
                elapsed = time.time() - start_time
                fps_current = current_frame_idx / elapsed
                remaining_frames = total_frames - current_frame_idx
                eta = remaining_frames / fps_current if fps_current > 0 else 0
                print(
                    f"📊 Progress: [{current_frame_idx}/{total_frames}] | Speed: {fps_current:.2f} FPS | ETA: {eta:.1f}s")

    except Exception as e:
        print(f"\n🚨 Critical failure along runtime pipeline layer: {str(e)}")
        raise e

    finally:
        # Resource cleanup
        out.release()
        cv2.destroyAllWindows()

        total_time = time.time() - start_time
        print("\n==============================================================================")
        print(f"🎉 SUCCESS: Deployment run completed in {total_time:.1f} seconds.")
        print(f"📦 Output saved locally: {output_path}")
        print("==============================================================================")


# ==============================================================================
# 🛠️ 2. LOCAL WORKSTATION RUN CONFIGURATION
# ==============================================================================
if __name__ == '__main__':
    # Update these paths to match your exact local workspace configuration
    LOCAL_WEIGHTS = r"C:\Users\User\Downloads\tier1_heavy_x\weights\best.pt"
    LOCAL_VIDEO_IN = r"C:\Users\User\Downloads\WhatsApp Video 2026-06-11 at 15.42.15.mp4"
    LOCAL_VIDEO_OUT = r"C:\Users\User\Downloads\processed_forest_tracking.mp4"

    # Set to True to verify performance visually; set to False to maximize processing speed
    SHOW_LIVE_STREAM = False

    run_real_world_pipeline(
        weights_path=LOCAL_WEIGHTS,
        video_path=LOCAL_VIDEO_IN,
        output_path=LOCAL_VIDEO_OUT,
        show_live=SHOW_LIVE_STREAM
    )
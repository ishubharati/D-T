import os
import sys
import time
import cv2
import torch
from ultralytics import YOLO


def run_real_world_verification(weights_path, video_path, output_path, show_live=False):
    print("==============================================================================")
    print("🖥️  LAUNCHING LOCAL WORKSTATION TRACKING DEPLOYMENT ENGINE")
    print("==============================================================================")

    if not torch.cuda.is_available():
        print("❌ ERROR: CUDA GPU infrastructure not detected by PyTorch environment.")
        sys.exit(1)

    print(f"🚀 Workstation GPU Latched: {torch.cuda.get_device_name(0)}")

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Target weights asset not found at local destination: {weights_path}")
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Source video footage file asset missing at: {video_path}")

    # Ensure output folder path exists cleanly
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print("🧠 Loading sequence-regularized model weights...")
    model = YOLO(weights_path)

    # Read clip baseline dimensions
    cap_meta = cv2.VideoCapture(video_path)
    total_frames = int(cap_meta.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap_meta.get(cv2.CAP_PROP_FPS))
    width = int(cap_meta.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_meta.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_meta.release()

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"\n🎬 Target Clip Source : {os.path.basename(video_path)} ({width}x{height} at {fps} FPS)")
    print(f"📦 Tracking Profile   : Active ByteTrack temporal matching architecture")
    print(f"⚙️ Running frame processing stream across {total_frames} target indices...")
    print("------------------------------------------------------------------------------")

    start_time = time.time()
    current_frame_idx = 0

    try:
        # Run live tracking stream using memory-safe lazy generator loop
        # We pass a low base confidence so ByteTrack can use its second-step association
        # algorithm to preserve track paths when vehicles are heavily occluded by foliage.
        results_generator = model.track(
            source=video_path,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=1088,  # Multiple of 32 optimization matching training tensors
            conf=0.15,  # Relaxed base gate to feed occluded candidate boxes to the tracker
            iou=0.45,  # NMS box overlap suppression control
            stream=True,
            device=0,  # RTX 4070 primary hardware core
            verbose=False
        )

        for r in results_generator:
            frame = r.orig_img
            if frame is None:
                break

            annotated_frame = frame.copy()
            boxes = r.boxes

            # If the engine successfully establishes confirmed track paths, parse them
            if boxes is not None and boxes.id is not None:
                clss = boxes.cls.cpu().numpy().tolist()
                confs = boxes.conf.cpu().numpy().tolist()
                ids = boxes.id.cpu().numpy().tolist()
                xyxy_coords = boxes.xyxy.cpu().numpy().astype(int)

                for i in range(len(ids)):
                    cls_id = int(clss[i])
                    class_name = model.names[cls_id]
                    conf = confs[i]
                    track_id = int(ids[i])
                    x1, y1, x2, y2 = xyxy_coords[i]

                    # Distinguish targeted visual assets clearly using signature colors
                    if cls_id in [0, 1]:  # pedestrian, people
                        color = (255, 0, 0)  # Solid Blue for humans
                    elif cls_id in [3, 4, 5, 8]:  # car, van, truck, bus
                        color = (0, 255, 0)  # Solid Green for primary vehicles
                    elif cls_id in [2, 9]:  # bicycle, motor
                        color = (0, 255, 255)  # Yellow for two-wheelers
                    else:
                        color = (255, 255, 255)  # White for general background fallback objects

                    # Render local workstation visual frame annotations
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    label = f"{class_name} #{track_id} {conf:.2f}"
                    cv2.putText(annotated_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            out.write(annotated_frame)
            current_frame_idx += 1

            if show_live:
                # Resize tracking output window to standard display size for live feedback loop
                cv2.imshow("RTX 4070 Real-World Verification Loop", cv2.resize(annotated_frame, (1280, 720)))
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n🛑 Pipeline manual shutdown shortcut caught from operator layout keyboard input.")
                    break

            if current_frame_idx % 200 == 0:
                elapsed = time.time() - start_time
                fps_current = current_frame_idx / elapsed
                remaining_frames = total_frames - current_frame_idx
                eta_seconds = remaining_frames / fps_current if fps_current > 0 else 0
                print(
                    f"📊 Tracking Progress: [{current_frame_idx}/{total_frames}] | Speed: {fps_current:.2f} FPS | ETA: {eta_seconds / 60:.1f}m")

    except Exception as e:
        print(f"\n🚨 Critical failure along localized runtime inference layer: {str(e)}")
        raise e

    finally:
        out.release()
        cv2.destroyAllWindows()
        print("\n==============================================================================")
        print(f"🎉 VERIFICATION COMPLETE: Frame processing terminated cleanly.")
        print(f"📦 Localized track asset export secured at: {output_path}")
        print("==============================================================================")


if __name__ == '__main__':
    # Verify these workstation storage directories point cleanly to your local disk paths
    LOCAL_WEIGHTS = r"C:\Drone_Project\models\forest_deployment_medium_frozen\weights\best.pt"
    LOCAL_VIDEO_IN = r"C:\Users\User\Downloads\WhatsApp Video 2026-06-11 at 15.42.15.mp4"
    LOCAL_VIDEO_OUT = r"C:\Users\User\Downloads\u_processed_forest_tracking.mp4"

    run_real_world_verification(
        weights_path=LOCAL_WEIGHTS,
        video_path=LOCAL_VIDEO_IN,
        output_path=LOCAL_VIDEO_OUT,
        show_live=False  # Switch to True if you want a live playback window up on your screen
    )
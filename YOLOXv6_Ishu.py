import os
import sys
import time
import cv2
import torch
from ultralytics import YOLO

# ==============================================================================
# DEPLOYMENT CONFIGURATION
# ==============================================================================

PERSON_CONF = 0.35
VEHICLE_CONF = 0.40

# Run at 640 first. If pedestrians are too small, change to 768.
IMAGE_SIZE = 640

TRACKER_FILE = "bytetrack.yaml"


def run_real_world_verification(weights_path, video_path, output_path, show_live=False):
    print("=" * 80)
    print("YOLO11x FOREST DEPLOYMENT")
    print("=" * 80)

    if not torch.cuda.is_available():
        print("CUDA not available.")
        sys.exit(1)

    print(f"GPU : {torch.cuda.get_device_name(0)}")

    if not os.path.exists(weights_path):
        raise FileNotFoundError(weights_path)

    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print("Loading model...")
    model = YOLO(weights_path)

    cap = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    print(f"Resolution : {width}x{height}")
    print(f"Frames     : {total_frames}")
    print(f"FPS        : {fps}")

    start = time.time()
    frame_no = 0

    # Track confirmation
    confirmed_tracks = {}

    try:

        results = model.track(
            source=video_path,
            stream=True,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=640,
            conf=0.25,
            iou=0.45,
            device=0,
            half=True,
            verbose=False,
        )

        for r in results:

            frame = r.orig_img

            if frame is None:
                break

            frame_no += 1

            display = frame.copy()

            elapsed = time.time() - start
            fps_live = frame_no / elapsed if elapsed > 0 else 0

            cv2.putText(
                display,
                f"FPS : {fps_live:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            if r.boxes is not None and r.boxes.id is not None:

                ids = r.boxes.id.cpu().numpy().astype(int)
                classes = r.boxes.cls.cpu().numpy().astype(int)
                confs = r.boxes.conf.cpu().numpy()
                coords = r.boxes.xyxy.cpu().numpy().astype(int)

                for track_id, cls_id, conf, box in zip(ids, classes, confs, coords):

                    name = model.names[cls_id]

                    # ----------------------------
                    # Class-specific confidence
                    # ----------------------------

                    if name == "pedestrian" and conf < PERSON_CONF:
                        continue

                    if name in ["car", "van", "truck", "bus"] and conf < VEHICLE_CONF:
                        continue

                    # ----------------------------
                    # Very broad sanity check only
                    # ----------------------------

                    x1, y1, x2, y2 = box

                    w = x2 - x1
                    h = y2 - y1

                    if w <= 0 or h <= 0:
                        continue

                    ratio = w / h

                    if name == "pedestrian":
                        if ratio < 0.20 or ratio > 6.0:
                            continue

                    elif name in ["car", "van", "truck", "bus"]:
                        if ratio < 0.30 or ratio > 8.0:
                            continue

                    # ----------------------------
                    # Track confirmation
                    # ----------------------------

                    confirmed_tracks.setdefault(track_id, 0)
                    confirmed_tracks[track_id] += 1

                    if confirmed_tracks[track_id] < 3:
                        continue
                    # ----------------------------
                    # Colours
                    # ----------------------------

                    if name == "pedestrian":
                        colour = (255, 0, 0)

                    elif name in ["car", "van", "truck", "bus"]:
                        colour = (0, 255, 0)

                    elif name in ["motor", "bicycle"]:
                        colour = (0, 255, 255)

                    else:
                        colour = (255, 255, 255)

                    cv2.rectangle(display, (x1, y1), (x2, y2), colour, 2)

                    label = f"{name}  ID:{track_id}  {conf:.2f}"

                    cv2.putText(
                        display,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        colour,
                        2,
                    )

            writer.write(display)

            if show_live:

                cv2.imshow(
                    "YOLO11x Forest Deployment",
                    cv2.resize(display, (1280, 720)),
                )

                key = cv2.waitKey(1)

                if key == ord("q"):
                    break

            if frame_no % 200 == 0:

                eta = (total_frames - frame_no) / fps_live if fps_live > 0 else 0

                print(
                    f"{frame_no}/{total_frames} | "
                    f"{fps_live:.2f} FPS | "
                    f"ETA {eta/60:.1f} min"
                )

    finally:

        writer.release()
        cv2.destroyAllWindows()

        print("\nFinished.")
        print(output_path)


if __name__ == "__main__":

    LOCAL_WEIGHTS = r"C:\Drone_Project\models\forest_yolo11x_stage1\weights\best.pt"

    LOCAL_VIDEO_IN = r"C:\Users\User\Downloads\WhatsApp Video 2026-06-11 at 15.42.15.mp4"

    LOCAL_VIDEO_OUT = r"C:\Users\User\Downloads\utf_processed_forest_tracking.mp4"

    run_real_world_verification(
        weights_path=LOCAL_WEIGHTS,
        video_path=LOCAL_VIDEO_IN,
        output_path=LOCAL_VIDEO_OUT,
        show_live=True,
    )
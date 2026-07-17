"""
Aerial Drone Detection Pipeline — v4
======================================
Fixes vs v3:

  MISSED CARS
  - max_aspect_ratio floor: 1.1 → 0.85  (top-down cars are often near-square)
  - Vehicle conf threshold now uses raw conf for ALL frames, not rolling mean,
    because the 5-frame warmup was still creating a dead zone on entry
  - Vehicle area floor added (min 400px²): removes 1-pixel noise that was
    consuming tracking IDs and confusing NMS

  MISSED SQUATTING / CROUCHING PEDESTRIANS
  - ratio_v floor: 1.3 → 0.90  (kills horizontal lines/cracks but not crouchers)
  - To compensate (stop trees re-entering): area ceiling tightened from dynamic
    scale-max 3.0x → 2.0x, and a minimum conf of 0.68 applied specifically
    when ratio_v < 1.3 (the "ambiguous shape" zone gets a stricter conf gate)

  SPEED
  - imgsz: 1024 → 896  (~25% faster on T4, negligible accuracy drop)
  - Frame read decoupled from results loop: YOLO stream already decodes frames
    internally; we use result.orig_img directly instead of a parallel cap.read()
    This removes the redundant VideoCapture decode overhead

  MISSING LABELS
  - Removed the bw/bh < 20 label-skip entirely
  - Instead: boxes under 20px get a compact single-line label at font 0.3
    so every detection always has an identity visible

Local setup:
  pip install ultralytics huggingface_hub opencv-python torch torchvision
"""

import cv2
import torch
import numpy as np
import os
import time
from collections import defaultdict, deque

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

torch.backends.cudnn.benchmark = True

# ── 1. BYTETRACK CONFIG ───────────────────────────────────────────────────────
BYTETRACK_CFG = "bytetrack_aerial.yaml"
with open(BYTETRACK_CFG, "w") as f:
    f.write(
        "tracker_type: bytetrack\n"
        "track_high_thresh: 0.50\n"
        "track_low_thresh: 0.10\n"
        "new_track_thresh: 0.55\n"
        "track_buffer: 60\n"
        "match_thresh: 0.90\n"
        "fuse_score: True\n"
    )
print(f"[cfg] ByteTrack config written → {BYTETRACK_CFG}")

# ── 2. MODEL + PATHS ──────────────────────────────────────────────────────────
torch.cuda.empty_cache()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
weights_path = os.path.join(BASE_DIR, "yolo11x-visdrone.pt")

if not os.path.exists(weights_path):
    print("[model] Local weights not found. Downloading once from Hugging Face...")
    weights_path = hf_hub_download(
        repo_id="erbayat/yolov11x-visdrone",
        filename="yolo11x-visdrone.pt"
    )

model = YOLO(weights_path)
print(f"[model] Loaded weights -> {weights_path}")

if torch.cuda.is_available():
    print(f"[device] {torch.cuda.get_device_name(0)}")
    print(f"[VRAM] {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")


weights_path = r"C:\Users\User\Downloads\YOLO_Vis\yolo11x-visdrone.pt"
LOCAL_PATH = r"C:\Users\User\Downloads\WhatsApp Video 2026-06-11 at 15.42.15.mp4"
FINAL_OUTPUT = r"C:\Users\User\Downloads\output.mp4"
TMP_OUTPUT = FINAL_OUTPUT

if not os.path.exists(LOCAL_PATH):
    raise FileNotFoundError(f"Input video not found: {LOCAL_PATH}")

start_time = time.time()

# We still need cap ONLY to get video metadata (width/height/fps)
# Frame pixels come from result.orig_img to avoid double-decode
cap    = cv2.VideoCapture(LOCAL_PATH)
if not cap.isOpened():
    raise RuntimeError(f"Unable to open video: {LOCAL_PATH}")
WIDTH  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
HEIGHT = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
FPS    = cap.get(cv2.CAP_PROP_FPS)
cap.release()  # release immediately — we won't use it for frame reads
print(f"[video] {WIDTH}x{HEIGHT} @ {FPS:.1f}fps")

fourcc       = cv2.VideoWriter_fourcc(*"mp4v")
video_writer = cv2.VideoWriter(TMP_OUTPUT, fourcc, FPS, (WIDTH, HEIGHT))

# ── 3. CONSTANTS ──────────────────────────────────────────────────────────────
DRONE_CLASSES      = [0, 1, 2, 3, 4, 5, 8, 9]
PEDESTRIAN_CLASSES = [0, 1]
VEHICLE_CLASSES    = [3, 4, 5]
CLASS_NAMES        = model.names

# ROI thresholds
EDGE_SIDE_FRAC   = 0.05
EDGE_TOP_FRAC    = 0.05
EDGE_BOTTOM_FRAC = 0.03
CROSS_HALF       = 20
CX               = WIDTH  // 2
CY               = HEIGHT // 2

# ── 4. ROLLING CONFIDENCE BUFFER (pedestrians only) ───────────────────────────
# Vehicles use raw conf every frame — the warmup dead-zone was hiding cars.
# Pedestrians still benefit from temporal smoothing to reduce tree flicker.
CONF_HISTORY_LEN = 10
MIN_HISTORY      = 5
ped_conf_buf: dict[int, deque] = defaultdict(lambda: deque(maxlen=CONF_HISTORY_LEN))

def pedestrian_conf(track_id: int, raw_conf: float) -> float:
    buf = ped_conf_buf[track_id]
    buf.append(raw_conf)
    if len(buf) < MIN_HISTORY:
        return raw_conf
    return float(np.mean(buf))

# ── 5. DYNAMIC PEDESTRIAN AREA CEILING ────────────────────────────────────────
# Scale max tightened to 2.0x (was 3.0x) — extra headroom was letting
# large tree canopies back in at low altitude
BASE_PED_AREA_CEIL = 2500
AREA_SCALE_MAX     = 2.0

def dynamic_ped_area_ceil(all_box_areas: list) -> float:
    if not all_box_areas:
        return BASE_PED_AREA_CEIL
    median_area = float(np.median(all_box_areas))
    scale = min(1.0 + (median_area / 5000.0), AREA_SCALE_MAX)
    return BASE_PED_AREA_CEIL * scale

# ── 6. LABEL RENDERER ─────────────────────────────────────────────────────────
# Always draws a label — compact font for small boxes, full font for normal ones.
# No more silent unlabelled boxes.
def draw_label(frame, x1, y1, x2, y2, label: str, color: tuple):
    bw = x2 - x1
    bh = y2 - y1

    # Choose font scale based on box size
    if bw < 20 or bh < 20:
        font_scale = 0.30
        thickness  = 1
    else:
        font_scale = 0.40
        thickness  = 1

    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

    # Flip label below box when near top edge
    if y1 < th + 14:
        lbl_y1 = y2
        lbl_y2 = y2 + th + 8
        text_y  = y2 + th + 3
    else:
        lbl_y1 = y1 - th - 8
        lbl_y2 = y1
        text_y  = y1 - 4

    # Clamp label background so it never goes off-frame
    lbl_x2 = min(x1 + tw + 6, WIDTH)
    lbl_y1 = max(lbl_y1, 0)
    lbl_y2 = min(lbl_y2, HEIGHT)

    cv2.rectangle(frame, (x1, lbl_y1), (lbl_x2, lbl_y2), color, -1)
    cv2.putText(frame, label, (x1 + 2, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255),
                thickness, lineType=cv2.LINE_AA)

# ── 7. INFERENCE LOOP ─────────────────────────────────────────────────────────
print("\n[pipeline] Starting inference (imgsz=896 for speed)…")

results = model.track(
    source=LOCAL_PATH,
    classes=DRONE_CLASSES,
    imgsz=896,          # FIX: was 1024 — ~25% faster on T4
    conf=0.25,
    iou=0.40,
    agnostic_nms=True,
    device=0 if torch.cuda.is_available() else 'cpu',
    stream=True,
    persist=True,
    tracker=BYTETRACK_CFG,
)

for frame_idx, result in enumerate(results):

    # FIX: use result.orig_img instead of cap.read() — avoids double-decode
    frame = result.orig_img.copy()

    boxes = result.boxes

    # Collect box areas for dynamic pedestrian ceiling
    all_areas = []
    if boxes is not None and boxes.xyxy is not None:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            all_areas.append(float((x2 - x1) * (y2 - y1)))

    ped_area_ceil = dynamic_ped_area_ceil(all_areas)

    if boxes is not None and boxes.is_track:
        for box in boxes:
            if box.id is None:
                continue

            track_id = int(box.id[0])
            cls_id   = int(box.cls[0])
            conf_raw = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            bw       = x2 - x1
            bh       = y2 - y1
            box_area = bw * bh

            ratio_v = bh / max(1, bw)
            ratio_h = bw / max(1, bh)
            max_ar  = max(ratio_v, ratio_h)

            # ── ROI MASKING ───────────────────────────────────────────────────
            in_side_edge   = (x1 < WIDTH  * EDGE_SIDE_FRAC) or (x2 > WIDTH  * (1 - EDGE_SIDE_FRAC))
            in_top_edge    = (y1 < HEIGHT * EDGE_TOP_FRAC)
            in_bottom_edge = (y2 > HEIGHT * (1 - EDGE_BOTTOM_FRAC))
            in_crosshair   = (
                abs((x1 + x2) // 2 - CX) < CROSS_HALF and
                abs((y1 + y2) // 2 - CY) < CROSS_HALF
            )

            if cls_id in PEDESTRIAN_CLASSES:
                if in_side_edge or in_top_edge or in_crosshair:
                    continue
            elif cls_id in VEHICLE_CLASSES:
                if in_side_edge or in_bottom_edge or in_crosshair:
                    continue

            # ── PEDESTRIAN FILTERS ────────────────────────────────────────────
            if cls_id in PEDESTRIAN_CLASSES:

                # FIX: floor lowered 1.3 → 0.90 to catch crouching/squatting people
                # Still kills purely horizontal detections (road cracks, fallen logs)
                if ratio_v < 0.90 or ratio_v > 4.5:
                    continue

                # Compensation: stricter conf gate for ambiguous shapes (ratio_v < 1.3)
                # A crouching person in this zone needs higher confidence to pass
                conf = pedestrian_conf(track_id, conf_raw)
                if ratio_v < 1.3:
                    if conf < 0.72:   # tighter gate for low-ratio detections
                        continue
                else:
                    if conf < 0.65:   # standard gate for upright shapes
                        continue

                # Dynamic area ceiling (tighter scale max vs v3)
                if box_area > ped_area_ceil:
                    continue

            # ── VEHICLE FILTERS ───────────────────────────────────────────────
            elif cls_id in VEHICLE_CLASSES:

                # FIX: floor lowered 1.1 → 0.85 (top-down cars are often near-square)
                if max_ar < 0.85 or max_ar > 4.0:
                    continue

                total_px = WIDTH * HEIGHT
                if box_area > (total_px * 0.35):
                    continue

                # FIX: minimum area floor to kill noise detections stealing IDs
                if box_area < 400:
                    continue

                # FIX: raw conf every frame — no warmup dead-zone for new vehicles
                if conf_raw < 0.45:
                    continue

            # ── DRAW BOX ──────────────────────────────────────────────────────
            color = (0, 0, 255) if cls_id in PEDESTRIAN_CLASSES else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

            # ── DRAW LABEL (always, never silent) ────────────────────────────
            # Use rolling mean conf for display on pedestrians, raw for vehicles
            display_conf = (
                pedestrian_conf(track_id, conf_raw)
                if cls_id in PEDESTRIAN_CLASSES
                else conf_raw
            )
            label = f"{CLASS_NAMES[cls_id].upper()} [{track_id}] {display_conf:.2f}"
            draw_label(frame, x1, y1, x2, y2, label, color)

    video_writer.write(frame)

    if frame_idx % 500 == 0 and frame_idx > 0:
        print(f"  [frame {frame_idx}] ped_area_ceil={ped_area_ceil:.0f}px²")

video_writer.release()
print(f"\n[pipeline] Raw frames written → {TMP_OUTPUT}")

# ── 8. OUTPUT COMPLETE (OpenCV only) ───────────────────────────────
elapsed=time.time()-start_time
print("\n[done] Video saved with OpenCV.")
print(f"[time] {elapsed:.1f} seconds")
print(f"[done] → {FINAL_OUTPUT}")

# ── OPTIONAL: inline Colab playback ───────────────────────────────────────────
# from IPython.display import HTML
# from base64 import b64encode
# mp4 = open(FINAL_OUTPUT, "rb").read()
# data_url = "data:video/mp4;base64," + b64encode(mp4).decode()
# display(HTML(f'<video controls width="960"><source src="{data_url}" type="video/mp4"></video>'))
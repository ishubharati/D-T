"""
Calibrated Forest Footage Test — imgsz=1088 + OSD masking + track confirmation
--------------------------------------------------------------------------------
Runs your trained checkpoint on the 12,000-frame forest test video with:

  - imgsz matching TRAINING (1088), not the 640 used in live deployment
  - OSD/border exclusion zone (default 5% margin on all sides)
  - Class-specific confidence thresholds (pedestrian vs vehicle, same as your
    deployment scripts, but overridable via CLI once you have real numbers)
  - ByteTrack persistent tracking + track-confirmation (a track must pass
    filters for N consecutive detections before it's drawn/counted --
    same online, frame-by-frame logic your deployment scripts use, not a
    lookahead trick, so this is a fair preview of real deployment behavior)
  - A LOOSE aspect-ratio sanity filter only (reject only extreme outliers).
    Deliberately not applying a tight aspect-ratio or area ceiling this
    round -- we don't have real percentile data yet, and re-introducing a
    strict filter here risks silently hiding cars again in the same run
    where we're trying to verify they show up. Real stats get logged
    instead, so you can set firm bounds AFTER seeing this run's numbers.

OUTPUTS:
  1. annotated video: only detections that pass conf + OSD + aspect-ratio
     sanity + track-confirmation are drawn (this is your best current
     preview of real deployment quality)
  2. raw_detections.csv: every single raw detection with pass/fail flags
     per filter stage, so you can see exactly which stage is rejecting
     anything that seems to be missing
  3. a funnel summary per class: raw count -> passed confidence -> passed
     OSD -> passed aspect-ratio sanity -> track-confirmed+displayed
  4. percentile stats (confidence, aspect ratio, area) per class, computed
     separately for (a) all raw detections and (b) confirmed/displayed
     detections only -- use the confirmed-only numbers to set your next
     round of real aspect-ratio/area bounds

USAGE:
    py forest_test_calibrated.py --weights "C:\\Drone_Project\\models\\forest_yolo11x_stage1\\weights\\best.pt" --video "C:\\path\\to\\12000_frame_forest_video.mp4" --output_dir "C:\\Drone_Project\\diagnostics\\calibrated_1088"
"""

import argparse
import csv
import time
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import torch
from ultralytics import YOLO


PALETTE = [
    (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
    (255, 0, 255), (255, 255, 0), (0, 128, 255), (128, 0, 255),
    (0, 255, 128), (255, 128, 0),
]

VEHICLE_CLASSES = {"car", "van", "truck", "bus"}


def percentile_report(values, label, indent="      "):
    if not values:
        print(f"{indent}{label}: (no detections)")
        return
    arr = np.array(values)
    pcts = [1, 5, 25, 50, 75, 95, 99]
    vals = np.percentile(arr, pcts)
    pct_str = "  ".join(f"p{p}={v:.3f}" for p, v in zip(pcts, vals))
    print(f"{indent}{label} (n={len(values)}): {pct_str}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--imgsz", type=int, default=1088, help="Match training imgsz.")
    ap.add_argument("--model_conf", type=float, default=0.10,
                     help="Low internal YOLO confidence gate -- real gating happens via "
                          "--pedestrian_conf / --vehicle_conf below. Kept low so we don't "
                          "lose anything before our own filters get a chance to see it.")
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--pedestrian_conf", type=float, default=0.35)
    ap.add_argument("--vehicle_conf", type=float, default=0.40)
    ap.add_argument("--other_class_conf", type=float, default=0.40,
                     help="Confidence threshold for classes that are neither pedestrian "
                          "nor a vehicle class (e.g. motor, people, bicycle, tricycle, bus).")
    ap.add_argument("--border_pct", type=float, default=0.05,
                     help="OSD/telemetry exclusion zone as a fraction of frame size on each edge.")
    ap.add_argument("--min_track_confirm", type=int, default=3,
                     help="Number of consecutive passing detections on the same track ID "
                          "before it is drawn/counted (matches your deployment scripts).")
    ap.add_argument("--pedestrian_ratio_min", type=float, default=0.15)
    ap.add_argument("--pedestrian_ratio_max", type=float, default=6.0)
    ap.add_argument("--vehicle_ratio_min", type=float, default=0.25)
    ap.add_argument("--vehicle_ratio_max", type=float, default=8.0)
    ap.add_argument("--max_frames", type=int, default=None)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available.")

    weights_path = Path(args.weights)
    video_path = Path(args.video)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not weights_path.exists():
        raise FileNotFoundError(weights_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Loading model from {weights_path}...")
    model = YOLO(str(weights_path))
    class_names = model.names

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    print(f"Video: {width}x{height} @ {fps:.1f}fps, {total_frames} frames")
    print(f"Inference imgsz: {args.imgsz} (training used 1088)")

    # active ROI after border exclusion
    roi_x1 = args.border_pct * width
    roi_y1 = args.border_pct * height
    roi_x2 = (1 - args.border_pct) * width
    roi_y2 = (1 - args.border_pct) * height
    print(f"OSD exclusion zone: {args.border_pct*100:.0f}% border on all sides "
          f"(active ROI: x[{roi_x1:.0f}-{roi_x2:.0f}] y[{roi_y1:.0f}-{roi_y2:.0f}])")

    csv_path = output_dir / "raw_detections.csv"
    video_out_path = output_dir / "calibrated_annotated.mp4"

    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "frame", "track_id", "class", "confidence", "x1", "y1", "x2", "y2",
        "box_w", "box_h", "aspect_ratio_w_over_h", "area_px", "area_pct_of_frame",
        "passed_confidence", "passed_osd", "passed_aspect_ratio",
        "track_confirm_count", "displayed"
    ])

    writer = cv2.VideoWriter(
        str(video_out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    frame_area = width * height
    confirmed_tracks = defaultdict(int)  # track_id -> consecutive pass count

    # funnel counters per class
    funnel = defaultdict(lambda: defaultdict(int))
    # stats for ALL raw detections (uncalibrated)
    raw_conf = defaultdict(list)
    raw_ratio = defaultdict(list)
    raw_area_pct = defaultdict(list)
    # stats for CONFIRMED/displayed detections only
    conf_conf = defaultdict(list)
    conf_ratio = defaultdict(list)
    conf_area_pct = defaultdict(list)

    print(f"\nRunning tracked inference (model_conf={args.model_conf}, imgsz={args.imgsz})...")
    start = time.time()
    frame_no = 0

    results = model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker="bytetrack.yaml",
        conf=args.model_conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=0,
        verbose=False,
    )

    for r in results:
        frame_no += 1
        if args.max_frames and frame_no > args.max_frames:
            break

        frame = r.orig_img
        if frame is None:
            continue

        disp = frame.copy()
        # draw the OSD/active-ROI boundary lightly for visual reference
        cv2.rectangle(disp, (int(roi_x1), int(roi_y1)), (int(roi_x2), int(roi_y2)),
                      (80, 80, 80), 1)

        if r.boxes is not None and len(r.boxes) > 0:
            has_ids = r.boxes.id is not None
            ids = r.boxes.id.cpu().numpy().astype(int) if has_ids else [-1] * len(r.boxes)
            classes = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            coords = r.boxes.xyxy.cpu().numpy()

            for tid, cid, conf, box in zip(ids, classes, confs, coords):
                cls_name = class_names[cid] if cid in class_names else f"UNK({cid})"
                x1, y1, x2, y2 = box
                box_w = max(x2 - x1, 1e-6)
                box_h = max(y2 - y1, 1e-6)
                ratio = box_w / box_h
                area_px = box_w * box_h
                area_pct = 100.0 * area_px / frame_area
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

                funnel[cls_name]["raw"] += 1
                raw_conf[cls_name].append(conf)
                raw_ratio[cls_name].append(ratio)
                raw_area_pct[cls_name].append(area_pct)

                # ---- confidence gate ----
                if cls_name == "pedestrian":
                    conf_thresh = args.pedestrian_conf
                elif cls_name in VEHICLE_CLASSES:
                    conf_thresh = args.vehicle_conf
                else:
                    conf_thresh = args.other_class_conf

                passed_confidence = conf >= conf_thresh
                if passed_confidence:
                    funnel[cls_name]["passed_confidence"] += 1

                # ---- OSD / border exclusion (center-in-active-ROI) ----
                passed_osd = (roi_x1 <= cx <= roi_x2) and (roi_y1 <= cy <= roi_y2)
                if passed_confidence and passed_osd:
                    funnel[cls_name]["passed_osd"] += 1

                # ---- loose aspect-ratio sanity check ----
                if cls_name == "pedestrian":
                    r_min, r_max = args.pedestrian_ratio_min, args.pedestrian_ratio_max
                elif cls_name in VEHICLE_CLASSES:
                    r_min, r_max = args.vehicle_ratio_min, args.vehicle_ratio_max
                else:
                    r_min, r_max = 0.1, 10.0  # very loose default for other classes

                passed_ratio = r_min <= ratio <= r_max
                if passed_confidence and passed_osd and passed_ratio:
                    funnel[cls_name]["passed_aspect_ratio"] += 1

                all_passed = passed_confidence and passed_osd and passed_ratio

                # ---- track confirmation (online, matches deployment logic) ----
                displayed = False
                if has_ids and tid >= 0:
                    if all_passed:
                        confirmed_tracks[tid] += 1
                    else:
                        # do NOT reset on a single miss -- avoids one bad frame nuking
                        # an otherwise-good track; only counts up on passes
                        pass

                    if all_passed and confirmed_tracks[tid] >= args.min_track_confirm:
                        displayed = True

                if displayed:
                    funnel[cls_name]["displayed"] += 1
                    conf_conf[cls_name].append(conf)
                    conf_ratio[cls_name].append(ratio)
                    conf_area_pct[cls_name].append(area_pct)

                    color = (255, 0, 0) if cls_name == "pedestrian" else (
                        (0, 255, 0) if cls_name in VEHICLE_CLASSES else (0, 255, 255)
                    )
                    p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                    cv2.rectangle(disp, p1, p2, color, 2)
                    label = f"{cls_name} ID:{tid} {conf:.2f}"
                    cv2.putText(disp, label, (p1[0], max(p1[1] - 8, 14)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

                csv_writer.writerow([
                    frame_no, tid, cls_name, f"{conf:.4f}",
                    f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}",
                    f"{box_w:.1f}", f"{box_h:.1f}", f"{ratio:.3f}",
                    f"{area_px:.1f}", f"{area_pct:.4f}",
                    int(passed_confidence), int(passed_osd), int(passed_ratio),
                    confirmed_tracks.get(tid, 0) if has_ids else 0,
                    int(displayed),
                ])

        cv2.putText(disp, f"frame {frame_no}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(disp)

        if frame_no % 500 == 0:
            elapsed = time.time() - start
            fps_proc = frame_no / elapsed if elapsed > 0 else 0
            print(f"  {frame_no}/{total_frames} frames | {fps_proc:.1f} fps processing")

    csv_file.close()
    writer.release()

    print(f"\nDone. Processed {frame_no} frames in {time.time()-start:.1f}s")
    print(f"CSV: {csv_path}")
    print(f"Annotated video: {video_out_path}")

    print("\n" + "=" * 78)
    print("FUNNEL SUMMARY (per class): raw -> passed conf -> passed OSD -> "
          "passed aspect ratio -> displayed (track-confirmed)")
    print("=" * 78)
    for cls_name in sorted(funnel.keys(), key=lambda c: -funnel[c]["raw"]):
        f = funnel[cls_name]
        print(f"\n{cls_name}:")
        print(f"    raw detections        : {f['raw']}")
        print(f"    passed confidence      : {f.get('passed_confidence', 0)}")
        print(f"    passed OSD/border      : {f.get('passed_osd', 0)}")
        print(f"    passed aspect ratio    : {f.get('passed_aspect_ratio', 0)}")
        print(f"    displayed (confirmed)  : {f.get('displayed', 0)}")

    print("\n" + "=" * 78)
    print("PERCENTILE STATS -- ALL RAW DETECTIONS (uncalibrated, includes noise)")
    print("=" * 78)
    for cls_name in sorted(raw_conf.keys(), key=lambda c: -len(raw_conf[c])):
        print(f"\n{cls_name}:")
        percentile_report(raw_conf[cls_name], "confidence")
        percentile_report(raw_ratio[cls_name], "aspect ratio (w/h)")
        percentile_report(raw_area_pct[cls_name], "area (% of frame)")

    print("\n" + "=" * 78)
    print("PERCENTILE STATS -- CONFIRMED/DISPLAYED DETECTIONS ONLY")
    print("(use THESE to set your next round of real aspect-ratio/area bounds)")
    print("=" * 78)
    for cls_name in sorted(conf_conf.keys(), key=lambda c: -len(conf_conf[c])):
        print(f"\n{cls_name}:")
        percentile_report(conf_conf[cls_name], "confidence")
        percentile_report(conf_ratio[cls_name], "aspect ratio (w/h)")
        percentile_report(conf_area_pct[cls_name], "area (% of frame)")

    print("\n" + "=" * 78)
    print("Open the annotated video and specifically check the car segment(s).")
    print("If cars now show up reliably, the imgsz fix + these filters are working.")
    print("If cars are still rare/absent, check the funnel numbers above for 'car':")
    print("  - low 'passed_confidence' relative to 'raw' -> threshold may be too strict")
    print("  - big drop at 'passed_osd' -> cars may be near frame edges, check border_pct")
    print("  - big drop at 'passed_aspect_ratio' -> ratio bounds may be too tight")
    print("  - big drop at 'displayed' vs 'passed_aspect_ratio' -> track confirmation")
    print("    may be too strict, or tracks are too short-lived (occlusion breaking IDs)")
    print("=" * 78)


if __name__ == "__main__":
    main()
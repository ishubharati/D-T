"""
Label Audit Script for YOLO-format datasets
---------------------------------------------
Draws bounding boxes + class names from YOLO .txt labels onto their
matching .jpg/.png images, and saves the results to an output folder
so you can flip through them like a contact sheet and check:

  1. Are boxes tight around the actual object?
  2. Is the class label correct?
  3. Are there obvious unlabeled objects (missed annotations)?
  4. Is there anything structurally wrong (wrong split, corrupt file, etc.)?

USAGE (run this on your Windows machine, not on Claude's sandbox):

    python audit_labels.py --dataset "C:\\Users\\User\\Downloads\\Master_Forest_Dataset\\Master_Forest_Dataset" --split train --sample 80

This will:
  - Read data.yaml to get class names automatically
  - Randomly sample N images from the given split
  - Draw their boxes with class name + normalized box info
  - Save annotated copies to <dataset>/audit_output/<split>/
  - Print a summary of class counts and any parsing errors found

After running, just open the audit_output fold
er in Windows Explorer
and flip through images like a photo gallery.
"""

import argparse
import os
import random
import sys
from pathlib import Path

import cv2
import yaml


def load_class_names(data_yaml_path: Path):
    with open(data_yaml_path, "r") as f:
        data = yaml.safe_load(f)
    names = data.get("names")
    if isinstance(names, dict):
        # e.g. {0: 'car', 1: 'truck', ...}
        names = [names[k] for k in sorted(names.keys())]
    return names


# Deterministic distinct colors per class (BGR for OpenCV)
PALETTE = [
    (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
    (255, 0, 255), (255, 255, 0), (0, 128, 255), (128, 0, 255),
    (0, 255, 128), (255, 128, 0),
]


def draw_boxes(image_path: Path, label_path: Path, class_names, out_path: Path, stats: dict):
    img = cv2.imread(str(image_path))
    if img is None:
        stats["unreadable_images"].append(str(image_path))
        return

    h, w = img.shape[:2]

    if not label_path.exists():
        stats["missing_label_files"].append(str(image_path))
        # still save the raw image so you can see it had zero annotations
        cv2.imwrite(str(out_path), img)
        return

    with open(label_path, "r") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

    if len(lines) == 0:
        stats["empty_label_files"].append(str(label_path))

    box_count_this_image = 0

    for line_no, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) < 5:
            stats["malformed_lines"].append(f"{label_path} (line {line_no}): '{line}'")
            continue

        try:
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
        except ValueError:
            stats["malformed_lines"].append(f"{label_path} (line {line_no}): '{line}'")
            continue

        # sanity check normalized ranges
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            stats["out_of_range_boxes"].append(f"{label_path} (line {line_no}): {line}")

        if cls_id < 0 or cls_id >= len(class_names):
            stats["unknown_class_ids"].append(f"{label_path} (line {line_no}): class_id={cls_id}")
            cls_name = f"UNK({cls_id})"
        else:
            cls_name = class_names[cls_id]
            stats["class_counts"][cls_name] = stats["class_counts"].get(cls_name, 0) + 1

        # convert normalized YOLO box -> pixel corners
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        # aspect ratio (height/width) - useful given your pedestrian/vehicle ratio filters
        px_w = max(x2 - x1, 1)
        px_h = max(y2 - y1, 1)
        ratio = px_h / px_w
        area = px_w * px_h
        area_pct = 100.0 * area / (w * h)

        color = PALETTE[cls_id % len(PALETTE)] if 0 <= cls_id < len(class_names) else (200, 200, 200)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label_text = f"{cls_name} r={ratio:.2f} a={area_pct:.2f}%"
        cv2.putText(img, label_text, (x1, max(y1 - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        box_count_this_image += 1

    stats["boxes_per_image"].append(box_count_this_image)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Path to Master_Forest_Dataset root (contains data.yaml, train/, val/, test/)")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"], help="Which split to audit")
    ap.add_argument("--sample", type=int, default=80, help="How many random images to sample")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)

    dataset_root = Path(args.dataset)
    data_yaml = dataset_root / "data.yaml"
    images_dir = dataset_root / args.split / "images"
    labels_dir = dataset_root / args.split / "labels"
    out_dir = dataset_root / "audit_output" / args.split

    if not data_yaml.exists():
        print(f"ERROR: data.yaml not found at {data_yaml}")
        sys.exit(1)
    if not images_dir.exists():
        print(f"ERROR: images dir not found at {images_dir}")
        sys.exit(1)
    if not labels_dir.exists():
        print(f"ERROR: labels dir not found at {labels_dir}")
        sys.exit(1)

    class_names = load_class_names(data_yaml)
    print(f"Loaded {len(class_names)} classes: {class_names}")

    image_files = [p for p in images_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    print(f"Found {len(image_files)} images in {images_dir}")

    if len(image_files) == 0:
        print("No images found, aborting.")
        sys.exit(1)

    sample_size = min(args.sample, len(image_files))
    sampled = random.sample(image_files, sample_size)

    stats = {
        "class_counts": {},
        "boxes_per_image": [],
        "missing_label_files": [],
        "empty_label_files": [],
        "malformed_lines": [],
        "unknown_class_ids": [],
        "out_of_range_boxes": [],
        "unreadable_images": [],
    }

    for img_path in sampled:
        label_path = labels_dir / (img_path.stem + ".txt")
        out_path = out_dir / img_path.name
        draw_boxes(img_path, label_path, class_names, out_path, stats)

    # ---- Print summary report ----
    print("\n" + "=" * 60)
    print(f"AUDIT SUMMARY — split='{args.split}', sampled {sample_size}/{len(image_files)} images")
    print("=" * 60)

    print("\nClass instance counts (in sampled images):")
    total_instances = sum(stats["class_counts"].values())
    for cls, count in sorted(stats["class_counts"].items(), key=lambda x: -x[1]):
        pct = 100.0 * count / total_instances if total_instances else 0
        print(f"  {cls:20s}: {count:5d}  ({pct:5.1f}%)")

    if stats["boxes_per_image"]:
        avg_boxes = sum(stats["boxes_per_image"]) / len(stats["boxes_per_image"])
        zero_box_images = sum(1 for c in stats["boxes_per_image"] if c == 0)
        print(f"\nAvg boxes per image: {avg_boxes:.2f}")
        print(f"Images with ZERO boxes: {zero_box_images} / {sample_size}")

    print(f"\nMissing label files (image has no .txt at all): {len(stats['missing_label_files'])}")
    for f in stats["missing_label_files"][:10]:
        print(f"    {f}")

    print(f"\nEmpty label files (.txt exists but has 0 lines): {len(stats['empty_label_files'])}")
    for f in stats["empty_label_files"][:10]:
        print(f"    {f}")

    print(f"\nMalformed lines (couldn't parse): {len(stats['malformed_lines'])}")
    for f in stats["malformed_lines"][:10]:
        print(f"    {f}")

    print(f"\nUnknown class IDs (outside data.yaml range): {len(stats['unknown_class_ids'])}")
    for f in stats["unknown_class_ids"][:10]:
        print(f"    {f}")

    print(f"\nOut-of-range normalized box values (possible pixel-coords-not-normalized bug): {len(stats['out_of_range_boxes'])}")
    for f in stats["out_of_range_boxes"][:10]:
        print(f"    {f}")

    print(f"\nUnreadable images (corrupt/unsupported): {len(stats['unreadable_images'])}")
    for f in stats["unreadable_images"][:10]:
        print(f"    {f}")

    print(f"\nAnnotated sample images written to: {out_dir}")
    print("Open that folder in Explorer and flip through them like a photo gallery.")
    print("=" * 60)


if __name__ == "__main__":
    main()
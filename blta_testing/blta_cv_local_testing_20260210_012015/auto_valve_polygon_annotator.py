#!/usr/bin/env python3
"""
Auto-annotate valve images with polygons using YOLO26 + AdvancedEllipseDetector.

Usage example (from this folder):

  python3 auto_valve_polygon_annotator.py ^
      --images-root Valve_Yolo26.coco ^
      --out-json Valve_Yolo26.coco\\auto_valve_polygons.json ^
      --model models\\best.pt ^
      --save-vis

This will:
  - Read images under --images-root (recursively, jpg/png/etc.).
  - Run YOLO26 (best.pt) to get rough valve boxes.
  - Refine each box with AdvancedEllipseDetector to get a precise ellipse.
  - Convert each ellipse to a polygon (40 points).
  - Write COCO-format JSON with polygons.
  - Save visual overlays into <images-root>/annotated_polygons/ WITHOUT
    modifying the original images.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Ensure we can import AdvancedEllipseDetector from this project
sys.path.insert(0, str(Path(__file__).parent))
from advanced_ellipse_detector import AdvancedEllipseDetector  # type: ignore


ROI_PADDING_PX = 35


def ellipse_to_polygon(center, axes, angle_deg, n_points=40):
    """Convert an ellipse (center, axes, angle) to a flat COCO-style polygon list."""
    cx, cy = center
    a = axes[0] / 2.0  # semi-major
    b = axes[1] / 2.0  # semi-minor

    theta = np.deg2rad(angle_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    poly = []
    for t in np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False):
        x_ell = a * np.cos(t)
        y_ell = b * np.sin(t)
        x = cx + x_ell * cos_t - y_ell * sin_t
        y = cy + x_ell * sin_t + y_ell * cos_t
        poly.append(float(x))
        poly.append(float(y))
    return poly


def polygon_to_bbox_and_area(poly):
    """Compute [x,y,w,h] bbox and polygon area from flat polygon list."""
    xs = np.array(poly[0::2], dtype=np.float32)
    ys = np.array(poly[1::2], dtype=np.float32)
    x_min = float(xs.min())
    y_min = float(ys.min())
    x_max = float(xs.max())
    y_max = float(ys.max())
    w = x_max - x_min
    h = y_max - y_min

    # Shoelace formula
    area = 0.5 * float(
        np.abs(
            np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))
        )
    )
    return [x_min, y_min, w, h], area


def collect_images(root: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sorted(
        [p for p in root.rglob("*") if p.suffix.lower() in exts],
        key=lambda p: str(p),
    )


def main():
    parser = argparse.ArgumentParser(description="Auto-annotate valves with polygons")
    parser.add_argument(
        "--images-root",
        type=str,
        required=True,
        help="Root folder containing valve images (e.g. Valve_Yolo26.coco)",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        required=True,
        help="Path to output COCO JSON file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/best.pt",
        help="YOLO26 model path (default: models/best.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="YOLO confidence threshold (default: 0.4)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.7,
        help="YOLO IoU threshold (default: 0.7)",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=15,
        help="Max detections per image (default: 15)",
    )
    parser.add_argument(
        "--save-vis",
        action="store_true",
        help="Save visualization images with drawn polygons",
    )
    args = parser.parse_args()

    images_root = Path(args.images_root).resolve()
    out_json = Path(args.out_json).resolve()

    if not images_root.exists():
        print(f"Images root does not exist: {images_root}")
        sys.exit(1)

    print(f"Loading YOLO model from: {args.model}")
    yolo_model = YOLO(args.model)
    ellipse_detector = AdvancedEllipseDetector()

    image_paths = collect_images(images_root)
    if not image_paths:
        print(f"No images found under {images_root}")
        sys.exit(1)

    print(f"Found {len(image_paths)} images")

    coco_images = []
    coco_annotations = []
    coco_categories = [
        {"id": 1, "name": "valve", "supercategory": "valve"}
    ]

    next_image_id = 1
    next_ann_id = 1

    vis_dir = None
    if args.save-vis:
        vis_dir = images_root / "annotated_polygons"
        vis_dir.mkdir(parents=True, exist_ok=True)

    for img_path in image_paths:
        print(f"\nProcessing: {img_path}")
        img = cv2.imread(str(img_path))
        if img is None:
            print("  WARNING: could not read image, skipping")
            continue

        h, w = img.shape[:2]
        image_id = next_image_id
        next_image_id += 1

        coco_images.append(
            {
                "id": image_id,
                "file_name": str(img_path.relative_to(images_root)),
                "width": w,
                "height": h,
            }
        )

        results = yolo_model(
            img,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            verbose=False,
        )
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            print("  No YOLO detections")
            continue

        masks = None
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()

        ann_polys_for_image = 0

        for i, box in enumerate(result.boxes):
            conf = float(box.conf[0])
            coords = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = coords.tolist()

            ix1 = max(0, int(np.floor(x1)) - ROI_PADDING_PX)
            iy1 = max(0, int(np.floor(y1)) - ROI_PADDING_PX)
            ix2 = min(w, int(np.ceil(x2)) + ROI_PADDING_PX)
            iy2 = min(h, int(np.ceil(y2)) + ROI_PADDING_PX)

            if ix2 <= ix1 or iy2 <= iy1:
                continue

            roi = img[iy1:iy2, ix1:ix2].copy()
            if roi.size == 0:
                continue

            roi_mask = None
            if masks is not None and i < masks.shape[0]:
                m = masks[i]
                mh, mw = m.shape[:2]
                mx1 = max(0, min(mw, ix1))
                mx2 = max(0, min(mw, ix2))
                my1 = max(0, min(mh, iy1))
                my2 = max(0, min(mh, iy2))
                roi_mask = m[my1:my2, mx1:mx2]
                if roi_mask.size == 0:
                    roi_mask = None
                else:
                    if roi_mask.shape[:2] != roi.shape[:2]:
                        roi_mask = cv2.resize(
                            roi_mask,
                            (roi.shape[1], roi.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    roi_mask = (roi_mask > 0.5).astype(np.uint8)
                    roi[roi_mask == 0] = 0

            ellipse_result, _ = ellipse_detector.detect(roi)

            if ellipse_result is not None:
                ecx_roi, ecy_roi = ellipse_result.center
                ecx_full = ecx_roi + ix1
                ecy_full = ecy_roi + iy1
                e_axes = (ellipse_result.axes[0], ellipse_result.axes[1])
                e_angle = ellipse_result.angle
            else:
                # Fallback: use bounding box
                ecx_full = (x1 + x2) / 2.0
                ecy_full = (y1 + y2) / 2.0
                e_axes = (x2 - x1, y2 - y1)
                e_angle = 0.0

            poly = ellipse_to_polygon(
                center=(ecx_full, ecy_full),
                axes=e_axes,
                angle_deg=e_angle,
                n_points=40,
            )

            for k in range(0, len(poly), 2):
                poly[k] = float(np.clip(poly[k], 0, w - 1))
                poly[k + 1] = float(np.clip(poly[k + 1], 0, h - 1))

            bbox, area = polygon_to_bbox_and_area(poly)

            ann = {
                "id": next_ann_id,
                "image_id": image_id,
                "category_id": 1,
                "segmentation": [poly],
                "area": float(area),
                "bbox": bbox,
                "iscrowd": 0,
                "score": conf,
            }
            coco_annotations.append(ann)
            next_ann_id += 1
            ann_polys_for_image += 1

            if vis_dir is not None:
                cv2.ellipse(
                    img,
                    (int(ecx_full), int(ecy_full)),
                    (int(e_axes[0] / 2.0), int(e_axes[1] / 2.0)),
                    e_angle,
                    0,
                    360,
                    (255, 0, 0),
                    2,
                )
                for k in range(0, len(poly), 2):
                    px = int(poly[k])
                    py = int(poly[k + 1])
                    cv2.circle(img, (px, py), 1, (0, 255, 0), -1)

        print(f"  Added {ann_polys_for_image} polygons")

        if vis_dir is not None and ann_polys_for_image > 0:
            out_vis_path = vis_dir / img_path.name
            cv2.imwrite(str(out_vis_path), img)

    coco = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": coco_categories,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2)
    print(f"\nSaved COCO annotations to: {out_json}")
    print(f"Total images: {len(coco_images)}, total polygons: {len(coco_annotations)}")


if __name__ == "__main__":
    main()


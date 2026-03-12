#!/usr/bin/env python3
"""
Show valves identified by YOLO26 segmentation model (best.pt).
Visualizes exactly how the segmentation masks look: colored overlay, contours, and bboxes.
Supports live camera (Gemini) or a single image via --image.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Optional: Gemini camera (Orbbec / Gemini 335L)
try:
    from pyorbbecsdk import Pipeline, Config, Context
    from pyorbbecsdk import OBSensorType, OBAlignMode, OBFormat
    HAS_ORBBEC = True
except ImportError:
    HAS_ORBBEC = False
    OBSensorType = OBAlignMode = OBFormat = None

sys.path.insert(0, str(Path(__file__).parent))
from ultralytics import YOLO

# Distinct BGR colors per valve (up to 10)
VALVE_COLORS = [
    (0, 255, 0),    # green
    (255, 0, 0),    # blue
    (0, 165, 255),  # orange
    (0, 255, 255),  # yellow
    (255, 0, 255),  # magenta
    (255, 255, 0),  # cyan
    (128, 0, 255),  # purple
    (0, 128, 255),  # brown
    (203, 192, 255), # pink
    (0, 215, 255),  # gold
]


def get_sensor_type(pipeline, sensor_name):
    try:
        return getattr(pipeline, sensor_name)
    except AttributeError:
        if HAS_ORBBEC and OBSensorType is not None:
            sensor_map = {'OB_SENSOR_COLOR': 'COLOR_SENSOR', 'OB_SENSOR_DEPTH': 'DEPTH_SENSOR'}
            mapped = sensor_map.get(sensor_name, sensor_name)
            return getattr(OBSensorType, mapped)
    raise RuntimeError(f"Could not access {sensor_name}")


def get_default_profile(profile_list):
    try:
        if hasattr(profile_list, 'get_default_video_stream_profile'):
            return profile_list.get_default_video_stream_profile()
        if hasattr(profile_list, 'get_profile'):
            return profile_list.get_profile(0)
        if hasattr(profile_list, '__getitem__'):
            return profile_list[0]
    except Exception:
        pass
    raise RuntimeError("Cannot access stream profiles")


def process_color_frame(color_frame):
    if color_frame is None:
        return None
    try:
        w = color_frame.get_width()
        h = color_frame.get_height()
        fmt = color_frame.get_format()
        data = np.asanyarray(color_frame.get_data())
    except Exception:
        return None
    expected = h * w * 3
    if HAS_ORBBEC and fmt == OBFormat.RGB and data.size == expected:
        return cv2.cvtColor(data.reshape((h, w, 3)), cv2.COLOR_RGB2BGR)
    if data.size == expected:
        return cv2.cvtColor(data.reshape((h, w, 3)), cv2.COLOR_RGB2BGR)
    if data.size < expected * 0.5:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    return None


def draw_segmentation_view(frame, results, conf_thresh=0.15):
    """
    Draw segmentation masks and bboxes on frame.
    Returns (overlay image, mask-only image).
    """
    overlay = frame.copy()
    h, w = frame.shape[:2]
    mask_only = np.zeros_like(frame)

    if results[0].boxes is None or len(results[0].boxes) == 0:
        return overlay, mask_only

    boxes = results[0].boxes
    masks = results[0].masks

    # Sort by x-center for consistent valve order
    order = np.argsort([(boxes.xyxy[i][0] + boxes.xyxy[i][2]) / 2 for i in range(len(boxes))])

    for idx, i in enumerate(order):
        box = boxes.xyxy[i].cpu().numpy()
        conf = float(boxes.conf[i].cpu().numpy())
        if conf < conf_thresh:
            continue

        color = VALVE_COLORS[idx % len(VALVE_COLORS)]
        x1, y1, x2, y2 = map(int, box)

        # Bbox
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        label = f"V{idx + 1} {conf:.2f}"
        cv2.putText(overlay, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Segmentation mask
        if masks is not None and i < len(masks.data):
            mask = masks.data[i].cpu().numpy()
            if mask.ndim == 2:
                if mask.shape[0] != h or mask.shape[1] != w:
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
                mask_bin = (mask > 0.5).astype(np.uint8)
                # Colored overlay (semi-transparent)
                overlay[mask_bin > 0] = (
                    0.5 * overlay[mask_bin > 0].astype(np.float32) +
                    0.5 * np.array(color, dtype=np.float32)
                ).astype(np.uint8)
                # Contour so boundary is clear
                contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, color, 2)
                # Mask-only view: only segmented region in color, rest black
                mask_only[mask_bin > 0] = color

    return overlay, mask_only


def run_image(model, image_path, conf, save_dir):
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Could not load image: {image_path}")
        return 1
    results = model(frame, conf=conf, iou=0.7, max_det=15, verbose=False)
    overlay, mask_only = draw_segmentation_view(frame, results, conf_thresh=conf)

    # Resize for display if large
    max_w = 1280
    if frame.shape[1] > max_w:
        scale = max_w / frame.shape[1]
        frame = cv2.resize(frame, (max_w, int(frame.shape[0] * scale)))
        overlay = cv2.resize(overlay, (frame.shape[1], frame.shape[0]))
        mask_only = cv2.resize(mask_only, (frame.shape[1], frame.shape[0]))

    cv2.imshow("Original", frame)
    cv2.imshow("Segmentation overlay (colored = mask)", overlay)
    cv2.imshow("Mask only (segmentation areas)", mask_only)
    print("Detections:", len(results[0].boxes) if results[0].boxes is not None else 0)
    print("Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_dir / "seg_overlay.jpg"), overlay)
        cv2.imwrite(str(save_dir / "seg_mask_only.jpg"), mask_only)
        print(f"Saved to {save_dir}")
    return 0


def run_camera(model, conf):
    if not HAS_ORBBEC:
        print("Orbbec SDK not available. Use --image to run on a single image.")
        return 1

    print("Opening Gemini camera...")
    try:
        context = Context()
        devices = context.query_devices()
        if not devices:
            print("No Gemini camera found.")
            return 1
        device = devices[0]
        pipeline = Pipeline(device)
        config = Config()
        sensor_color = get_sensor_type(pipeline, 'OB_SENSOR_COLOR')
        profile_list = pipeline.get_stream_profile_list(sensor_color)
        color_profile = None
        if HAS_ORBBEC and hasattr(OBFormat, 'RGB'):
            try:
                color_profile = profile_list.get_video_stream_profile(1280, 800, OBFormat.RGB, 30)
            except Exception:
                pass
        if color_profile is None:
            color_profile = get_default_profile(profile_list)
        config.enable_stream(color_profile)
        pipeline.start(config)
    except Exception as e:
        print(f"Camera error: {e}")
        return 1

    print("Live view: segmentation overlay. Press 'q' to quit.")
    try:
        while True:
            frameset = pipeline.wait_for_frames(100)
            if frameset is None:
                continue
            cf = frameset.get_color_frame()
            if cf is None:
                continue
            frame = process_color_frame(cf)
            if frame is None:
                continue

            results = model(frame, conf=conf, iou=0.7, max_det=15, verbose=False)
            overlay, mask_only = draw_segmentation_view(frame, results, conf_thresh=conf)

            # Resize for display
            max_w = 1280
            if overlay.shape[1] > max_w:
                scale = max_w / overlay.shape[1]
                overlay = cv2.resize(overlay, (max_w, int(overlay.shape[0] * scale)))
                mask_only = cv2.resize(mask_only, (overlay.shape[1], overlay.shape[0]))

            n = len(results[0].boxes) if results[0].boxes is not None else 0
            cv2.putText(overlay, f"Valves: {n}  [q] quit", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("YOLO26 segmentation", overlay)
            cv2.imshow("Mask only", mask_only)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cv2.destroyAllWindows()
        pipeline.stop()
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Show YOLO26 segmentation: valves with mask overlay and mask-only view.")
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="Model path (default: models/best.pt)")
    parser.add_argument("--image", "-i", type=str, default=None,
                        help="Run on this image instead of live camera")
    parser.add_argument("--conf", type=float, default=0.15,
                        help="Confidence threshold (default: 0.15)")
    parser.add_argument("--save", type=str, default=None,
                        help="Save overlay and mask-only images to this directory (only with --image)")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir if (script_dir / "models").exists() else script_dir.parent
    model_path = Path(args.model) if args.model else (project_root / "models" / "best.pt")
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return 1

    model = YOLO(str(model_path))
    print(f"Model: {model_path}")

    if args.image:
        return run_image(model, args.image, args.conf, args.save)
    return run_camera(model, args.conf)


if __name__ == "__main__":
    sys.exit(main())

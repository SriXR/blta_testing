#!/usr/bin/env python3
"""
One-frame strict IR testing pipeline:
- YOLO on RGB (unchanged behavior)
- Ellipse/center on IR ROI only
- Depth lookup directly at IR center
- Terminal outputs only
"""

import argparse
import sys
import time
import gc
from pathlib import Path
from typing import List

import cv2
import numpy as np
from pyorbbecsdk import Config, Pipeline
from ultralytics import YOLO

try:
    from pyorbbecsdk import OBFormat, OBFrameType, OBSensorType
    HAS_OB = True
except ImportError:
    HAS_OB = False
    OBFormat = OBFrameType = OBSensorType = None

from advanced_ellipse_detector_ir import AdvancedEllipseDetectorIR

NUM_VALVES = 5


def get_sensor_type(pipeline, sensor_name):
    try:
        return getattr(pipeline, sensor_name)
    except AttributeError:
        if HAS_OB and OBSensorType is not None:
            sensor_map = {
                "OB_SENSOR_COLOR": "COLOR_SENSOR",
                "OB_SENSOR_DEPTH": "DEPTH_SENSOR",
            }
            mapped_name = sensor_map.get(sensor_name, sensor_name)
            try:
                return getattr(OBSensorType, mapped_name)
            except AttributeError:
                pass
    raise RuntimeError(f"Could not access {sensor_name}")


def get_default_profile(profile_list):
    try:
        if hasattr(profile_list, "get_default_video_stream_profile"):
            return profile_list.get_default_video_stream_profile()
        if hasattr(profile_list, "get_profile"):
            return profile_list.get_profile(0)
        if hasattr(profile_list, "__getitem__"):
            return profile_list[0]
    except Exception:
        pass
    raise RuntimeError("Cannot access profiles")


def process_color_frame(color_frame):
    if color_frame is None:
        return None
    try:
        width = color_frame.get_width()
        height = color_frame.get_height()
        color_format = color_frame.get_format()
    except Exception:
        return None

    data = np.asanyarray(color_frame.get_data())
    try:
        if HAS_OB and OBFormat is not None:
            if color_format == OBFormat.RGB:
                image = np.resize(data, (height, width, 3))
                return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            elif color_format == OBFormat.BGR:
                return np.resize(data, (height, width, 3))
            elif color_format == OBFormat.YUYV:
                image = np.resize(data, (height, width, 2))
                return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_YUYV)
            elif color_format == OBFormat.MJPG:
                return cv2.imdecode(data, cv2.IMREAD_COLOR)
            elif color_format == OBFormat.UYVY:
                image = np.resize(data, (height, width, 2))
                return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_UYVY)
        expected_size = width * height * 3
        if data.size == expected_size:
            image = np.resize(data, (height, width, 3))
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if data.size < expected_size * 0.5:
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        pass
    return None


def process_depth_frame(depth_frame, depth_scale):
    if depth_frame is None:
        return None
    try:
        width = depth_frame.get_width()
        height = depth_frame.get_height()
        depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
        depth_data = depth_data.reshape((height, width))
        depth_data = depth_data.astype(np.float32) * depth_scale
        depth_data = np.where((depth_data > 0.020) & (depth_data < 10.0), depth_data, 0)
        return (depth_data * 1000).astype(np.uint16)  # mm
    except Exception:
        return None


def process_ir_frame_sdk(ir_frame):
    """Exact SDK sample IR processing. Returns grayscale uint8 (H,W) or None."""
    if ir_frame is None:
        return None
    try:
        ir_frame = ir_frame.as_video_frame()
    except Exception:
        pass
    try:
        ir_data = np.asanyarray(ir_frame.get_data())
        width = ir_frame.get_width()
        height = ir_frame.get_height()
        ir_format = ir_frame.get_format()
    except Exception:
        return None

    if HAS_OB and ir_format == OBFormat.Y8:
        ir_data = np.resize(ir_data, (height, width, 1))
        data_type = np.uint8
        image_dtype = cv2.CV_8UC1
        max_data = 255
    elif HAS_OB and ir_format == OBFormat.MJPG:
        ir_data = cv2.imdecode(ir_data, cv2.IMREAD_UNCHANGED)
        if ir_data is None:
            return None
        ir_data = np.resize(ir_data, (height, width, 1))
        data_type = np.uint8
        image_dtype = cv2.CV_8UC1
        max_data = 255
    else:
        ir_data = np.frombuffer(ir_data, dtype=np.uint16)
        data_type = np.uint16
        image_dtype = cv2.CV_16UC1
        max_data = 65535
        ir_data = np.resize(ir_data, (height, width, 1))

    cv2.normalize(ir_data, ir_data, 0, max_data, cv2.NORM_MINMAX, dtype=image_dtype)
    ir_data = ir_data.astype(data_type)
    if data_type == np.uint16:
        ir_data = (ir_data / 256).astype(np.uint8)
    return ir_data.reshape((height, width))


def release_pipeline(pipeline):
    """Stop pipeline and force cleanup so next Pipeline() gets the device."""
    try:
        pipeline.stop()
    except Exception:
        pass
    del pipeline
    gc.collect()
    time.sleep(0.5)


def build_preview(rgb, ir_gray, label="C/Space capture, Q quit"):
    h, w = 360, 640
    if rgb is None:
        left = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(left, "RGB waiting...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    else:
        left = cv2.resize(rgb, (w, h))
    if ir_gray is None:
        right = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(right, "IR waiting...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    else:
        right = cv2.cvtColor(cv2.resize(ir_gray, (w, h)), cv2.COLOR_GRAY2BGR)
    cv2.putText(left, "RGB", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(right, "IR", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    combined = np.hstack([left, right])
    cv2.putText(combined, label, (10, combined.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    return combined


def get_ir_intrinsics_from_device():
    pipeline = Pipeline()
    try:
        cp = pipeline.get_camera_param()
        if hasattr(cp, "ir_intrinsic") and cp.ir_intrinsic.fx > 0:
            i = cp.ir_intrinsic
            return {"fx": i.fx, "fy": i.fy, "cx": i.cx, "cy": i.cy}
        if hasattr(cp, "depth_intrinsic") and cp.depth_intrinsic.fx > 0:
            i = cp.depth_intrinsic
            return {"fx": i.fx, "fy": i.fy, "cx": i.cx, "cy": i.cy}
    except Exception:
        pass
    finally:
        del pipeline
        gc.collect()
    return {"fx": 413.88, "fy": 413.88, "cx": 423.34, "cy": 239.67}


def calculate_3d_position(cx_img, cy_img, depth_map, fx, fy, cx, cy):
    y, x = int(cy_img), int(cx_img)
    if not (0 <= y < depth_map.shape[0] and 0 <= x < depth_map.shape[1]):
        return None
    depth_at_center = float(depth_map[y, x])
    if depth_at_center > 0 and depth_at_center < 50000:
        z_mm = depth_at_center
    else:
        roi = depth_map[max(0, y - 5):min(depth_map.shape[0], y + 6),
                        max(0, x - 5):min(depth_map.shape[1], x + 6)]
        valid = roi[roi > 0]
        if len(valid) == 0:
            return None
        z_mm = float(np.median(valid))
    z_m = z_mm / 1000.0
    x_m = (x - cx) * z_m / fx
    y_m = (y - cy) * z_m / fy
    return (x_m, y_m, z_m)


def _box_inside(a: tuple, b: tuple, tol: int = 2) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    if (ax1, ay1, ax2, ay2) == (bx1, by1, bx2, by2):
        return False
    return bx1 <= ax1 + tol and by1 <= ay1 + tol and ax2 <= bx2 + tol and ay2 <= by2 + tol


def _box_iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def filter_nested_boxes_and_select(boxes_list: List[tuple]) -> List[tuple]:
    if not boxes_list:
        return []
    outer = [item for i, item in enumerate(boxes_list)
             if not any(_box_inside(item[:4], other[:4]) for j, other in enumerate(boxes_list) if i != j)]
    skip = set()
    for i in range(len(outer)):
        if i in skip:
            continue
        box_i = outer[i][:4]
        area_i = (box_i[2] - box_i[0]) * (box_i[3] - box_i[1])
        for j in range(i + 1, len(outer)):
            if j in skip:
                continue
            if _box_iou(box_i, outer[j][:4]) > 0.5:
                area_j = (outer[j][2] - outer[j][0]) * (outer[j][3] - outer[j][1])
                if area_j > area_i:
                    skip.add(i)
                    break
                skip.add(j)
    deduped = [outer[i] for i in range(len(outer)) if i not in skip]
    deduped.sort(key=lambda item: (item[0] + item[2]) / 2.0)
    return deduped[:NUM_VALVES]


def main():
    parser = argparse.ArgumentParser(description="One-frame IR geometry test")
    parser.add_argument("--model", "-m", type=str, default=None, help="YOLO model path")
    parser.add_argument("--pad", type=int, default=10, help="Extra padding (px) after ROI expansion")
    parser.add_argument("--roi-expand", type=float, default=0.35, help="Expand YOLO bbox by this fraction (0.35=35%%)")
    args = parser.parse_args()

    print("=" * 72)
    print("GEMINI LOCAL TESTING IR (STRICT IR GEOMETRY, ONE FRAME)")
    print("=" * 72)

    if not HAS_OB:
        print("pyorbbecsdk OBSensorType/OBFormat/OBFrameType required.")
        return 1

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir if (script_dir / "models").exists() else script_dir.parent

    ir_intr = get_ir_intrinsics_from_device()
    fx_ir, fy_ir, cx_ir_cam, cy_ir_cam = ir_intr["fx"], ir_intr["fy"], ir_intr["cx"], ir_intr["cy"]
    print(f"IR intrinsics: fx={fx_ir:.2f}, fy={fy_ir:.2f}, cx={cx_ir_cam:.2f}, cy={cy_ir_cam:.2f}")

    # ---- Step 1: RGB + Depth capture ----
    print("\nStep 1/2: RGB+Depth preview. Press C/Space to capture, Q to quit.")
    pipeline = Pipeline()
    device = pipeline.get_device()
    config = Config()
    sensor_color = get_sensor_type(pipeline, "OB_SENSOR_COLOR")
    sensor_depth = get_sensor_type(pipeline, "OB_SENSOR_DEPTH")
    color_profile = get_default_profile(pipeline.get_stream_profile_list(sensor_color))
    depth_profile = get_default_profile(pipeline.get_stream_profile_list(sensor_depth))
    config.enable_stream(color_profile)
    config.enable_stream(depth_profile)
    pipeline.start(config)

    depth_scale = 0.001
    try:
        ds = device.get_depth_scale()
        if ds > 0:
            depth_scale = ds
    except Exception:
        pass

    rgb = None
    depth = None
    for _ in range(500):
        frames = pipeline.wait_for_frames(200)
        if frames is None:
            continue
        rgb = process_color_frame(frames.get_color_frame())
        depth = process_depth_frame(frames.get_depth_frame(), depth_scale)
        preview = build_preview(rgb, None, "Step 1/2: RGB+Depth | C/Space capture, Q quit")
        cv2.imshow("Preview", preview)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            release_pipeline(pipeline)
            cv2.destroyAllWindows()
            print("Quit by user.")
            return 0
        if key in (ord("c"), ord("C"), ord(" ")):
            if rgb is not None and depth is not None:
                break
            print("RGB/Depth not ready yet, waiting...")

    release_pipeline(pipeline)

    if rgb is None or depth is None:
        cv2.destroyAllWindows()
        print("Failed to capture RGB/Depth.")
        return 1
    print(f"  RGB captured: {rgb.shape}, Depth captured: {depth.shape}")

    # ---- Step 2: IR-only capture (exact SDK sample pattern) ----
    print("\nStep 2/2: IR-only preview. Press C/Space to capture, Q to quit.")
    config_ir = Config()
    pipeline_ir = Pipeline()
    device_ir = pipeline_ir.get_device()
    sensor_list = device_ir.get_sensor_list()

    # Gemini 336L has LEFT_IR / RIGHT_IR, not generic IR
    has_left_ir = False
    has_generic_ir = False
    for s in range(len(sensor_list)):
        st = sensor_list[s].get_type()
        if st == OBSensorType.LEFT_IR_SENSOR:
            has_left_ir = True
        if st == OBSensorType.IR_SENSOR:
            has_generic_ir = True

    if has_left_ir:
        config_ir.enable_video_stream(OBSensorType.LEFT_IR_SENSOR)
        ir_frame_type = OBFrameType.LEFT_IR_FRAME
        print("  Using LEFT_IR_SENSOR (stereo camera)")
    elif has_generic_ir:
        config_ir.enable_video_stream(OBSensorType.IR_SENSOR)
        ir_frame_type = OBFrameType.IR_FRAME
        print("  Using IR_SENSOR")
    else:
        print("  No IR sensor found on device!")
        available = [str(sensor_list[s].get_type()) for s in range(len(sensor_list))]
        print(f"  Available sensors: {available}")
        release_pipeline(pipeline_ir)
        cv2.destroyAllWindows()
        return 1

    pipeline_ir.start(config_ir)

    ir = None
    for idx in range(500):
        try:
            frames = pipeline_ir.wait_for_frames(100)
            if frames is None:
                continue
            ir_frame = frames.get_frame(ir_frame_type)
            ir = process_ir_frame_sdk(ir_frame)

            if idx < 5 or (idx % 50 == 0 and ir is None):
                print(f"  [IR {idx}] frame={'ok' if ir_frame is not None else 'None'}, "
                      f"decoded={'ok ' + str(ir.shape) if ir is not None else 'None'}")

            preview = build_preview(rgb, ir, "Step 2/2: IR-only | C/Space capture, Q quit")
            cv2.imshow("Preview", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                release_pipeline(pipeline_ir)
                cv2.destroyAllWindows()
                print("Quit by user.")
                return 0
            if key in (ord("c"), ord("C"), ord(" ")):
                if ir is not None:
                    break
                print("IR not ready yet, waiting...")
        except KeyboardInterrupt:
            break

    release_pipeline(pipeline_ir)
    cv2.destroyAllWindows()

    if ir is None:
        print("Failed to capture IR.")
        return 1
    print(f"  IR captured: {ir.shape}")

    # ---- Show final captured pair (auto-timeout 5s) ----
    final = build_preview(rgb, ir, "Captured! Any key or 5s timeout to process...")
    cv2.imshow("Preview", final)
    t0 = time.time()
    while time.time() - t0 < 5.0:
        k = cv2.waitKey(100) & 0xFF
        if k != 255:
            break
        try:
            if cv2.getWindowProperty("Preview", cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            break
    cv2.destroyAllWindows()
    cv2.waitKey(1)

    # ---- Processing ----
    if depth.shape[:2] != ir.shape[:2]:
        depth = cv2.resize(depth, (ir.shape[1], ir.shape[0]), interpolation=cv2.INTER_NEAREST)

    rgb_h, rgb_w = rgb.shape[:2]
    ir_h, ir_w = ir.shape[:2]
    sx = ir_w / max(1, rgb_w)
    sy = ir_h / max(1, rgb_h)

    if args.model:
        model_path = Path(args.model)
        if not model_path.is_absolute():
            model_path = project_root / model_path
        yolo = YOLO(str(model_path))
    else:
        trained = project_root / "models" / "yolo11s_5valves_trained.pt"
        local = project_root / "models" / "yolo11s.pt"
        yolo = YOLO(str(trained if trained.exists() else (local if local.exists() else "yolo11s.pt")))

    ellipse_detector = AdvancedEllipseDetectorIR()

    results = yolo(rgb, conf=0.25, iou=0.7, max_det=15, verbose=False)
    raw_boxes = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        raw_boxes.append((x1, y1, x2, y2, float(box.conf[0])))
    selected_boxes = filter_nested_boxes_and_select(raw_boxes)

    print(f"\nYOLO raw boxes: {len(raw_boxes)}, selected: {len(selected_boxes)}")
    if len(selected_boxes) == 0:
        print("No valves after RGB YOLO filtering.")
        return 0

    rows = []
    ir_rois_for_vis = []
    for idx, (x1, y1, x2, y2, conf) in enumerate(selected_boxes, 1):
        # Scale RGB bbox to IR pixel space
        raw_ix1 = int(x1 * sx)
        raw_iy1 = int(y1 * sy)
        raw_ix2 = int(x2 * sx)
        raw_iy2 = int(y2 * sy)

        # Expand bbox by --roi-expand fraction (centered expansion)
        bw = raw_ix2 - raw_ix1
        bh = raw_iy2 - raw_iy1
        expand_w = int(bw * args.roi_expand / 2)
        expand_h = int(bh * args.roi_expand / 2)
        ix1 = max(0, raw_ix1 - expand_w - args.pad)
        iy1 = max(0, raw_iy1 - expand_h - args.pad)
        ix2 = min(ir_w, raw_ix2 + expand_w + args.pad)
        iy2 = min(ir_h, raw_iy2 + expand_h + args.pad)

        ir_rois_for_vis.append((ix1, iy1, ix2, iy2))

        if ix2 <= ix1 or iy2 <= iy1:
            rows.append((idx, "invalid_roi", None, None, None, None, None, None))
            continue

        ir_roi = ir[iy1:iy2, ix1:ix2]
        depth_roi = depth[iy1:iy2, ix1:ix2]

        print(f"  V{idx}: ellipse on IR ROI {ir_roi.shape} ...", end=" ", flush=True)
        t_ell = time.time()
        ellipse_result, _ = ellipse_detector.detect(ir_roi, depth_roi=depth_roi)
        dt_ell = time.time() - t_ell
        if ellipse_result is None:
            print(f"not found ({dt_ell:.2f}s)")
            rows.append((idx, "ellipse_not_found", None, None, None, None, None, None))
            continue
        print(f"conf={ellipse_result.confidence:.0f}% ({dt_ell:.2f}s)")

        cx_ir = float(ix1 + ellipse_result.center[0])
        cy_ir = float(iy1 + ellipse_result.center[1])
        yi, xi = int(round(cy_ir)), int(round(cx_ir))
        depth_mm = float(depth[yi, xi]) if (0 <= yi < depth.shape[0] and 0 <= xi < depth.shape[1]) else 0.0
        if depth_mm <= 0:
            d_roi = depth[max(0, yi - 3):min(depth.shape[0], yi + 4),
                          max(0, xi - 3):min(depth.shape[1], xi + 4)]
            valid = d_roi[d_roi > 0]
            depth_mm = float(np.median(valid)) if len(valid) > 0 else 0.0

        pos = calculate_3d_position(cx_ir, cy_ir, depth, fx_ir, fy_ir, cx_ir_cam, cy_ir_cam)
        x_mm = pos[0] * 1000.0 if pos else 0.0
        y_mm = pos[1] * 1000.0 if pos else 0.0
        z_mm = pos[2] * 1000.0 if pos else depth_mm
        rows.append((idx, "ok", cx_ir, cy_ir, depth_mm, x_mm, y_mm, z_mm))

    print("\nResults (strict IR geometry):")
    print(f"{'Valve':<6} {'status':<16} {'cx_ir':>10} {'cy_ir':>10} {'depth_mm':>10} {'X_mm':>10} {'Y_mm':>10} {'Z_mm':>10}")
    print("-" * 92)
    for r in rows:
        valve_id, status, cx_ir, cy_ir, dmm, xmm, ymm, zmm = r
        if status != "ok":
            print(f"V{valve_id:<5} {status:<16}")
        else:
            print(f"V{valve_id:<5} {status:<16} "
                  f"{cx_ir:>10.2f} {cy_ir:>10.2f} {dmm:>10.2f} {xmm:>10.2f} {ymm:>10.2f} {zmm:>10.2f}")

    # ---- Save raw captures for debugging ----
    cv2.imwrite(str(script_dir / "ir_raw.png"), ir)
    cv2.imwrite(str(script_dir / "rgb_raw.png"), rgb)
    print(f"Saved raw: {script_dir / 'ir_raw.png'}, {script_dir / 'rgb_raw.png'}")

    # ---- Visualization: draw ROI boxes + centers on IR ----
    if ir.ndim == 2:
        ir_vis = cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)
    else:
        ir_vis = ir.copy()

    colors = [(0, 255, 0), (255, 200, 0), (0, 200, 255), (255, 0, 200), (100, 255, 100)]
    for idx, (ix1, iy1, ix2, iy2) in enumerate(ir_rois_for_vis, 1):
        color = colors[(idx - 1) % len(colors)]
        cv2.rectangle(ir_vis, (ix1, iy1), (ix2, iy2), color, 2)
        cv2.putText(ir_vis, f"V{idx}", (ix1 + 4, iy1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    for r in rows:
        valve_id, status, cx_v, cy_v, *_ = r
        if status == "ok" and cx_v is not None:
            center = (int(round(cx_v)), int(round(cy_v)))
            color = colors[(valve_id - 1) % len(colors)]
            cv2.circle(ir_vis, center, 5, (0, 0, 255), -1)
            cv2.circle(ir_vis, center, 6, color, 1)
            cv2.putText(ir_vis, f"({cx_v:.1f},{cy_v:.1f})",
                        (center[0] + 8, center[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

    save_path = str(script_dir / "ir_results.jpg")
    cv2.imwrite(save_path, ir_vis)
    print(f"\nSaved: {save_path}")

    cv2.imshow("IR Results", ir_vis)
    print("Showing IR results (press any key or wait 30s)...")
    t0 = time.time()
    while time.time() - t0 < 30.0:
        k = cv2.waitKey(100) & 0xFF
        if k != 255:
            break
        try:
            if cv2.getWindowProperty("IR Results", cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            break
    cv2.destroyAllWindows()
    cv2.waitKey(1)

    return 0


if __name__ == "__main__":
    sys.exit(main())

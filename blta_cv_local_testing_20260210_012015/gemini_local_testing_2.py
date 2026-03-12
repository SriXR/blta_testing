#!/usr/bin/env python3
"""
Gemini Local Testing 2 - Single frame capture
Captures ONE image from Gemini camera and processes it:
- Detects valves using YOLO11s
- Uses Advanced Ellipse Detector for center detection
- Gets depth from depth map
- Calculates tilt
- Shows results immediately (no Kalman filter - single frame)
- Same output format: X_m, Y_m, Z_m, Tilt_deg, line metrics
"""

import argparse
import cv2
import numpy as np
import time
import signal
import atexit
from pathlib import Path
from datetime import datetime
from pyorbbecsdk import Pipeline, Config, Context
from ultralytics import YOLO
import sys
from typing import List, Tuple
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from advanced_ellipse_detector import AdvancedEllipseDetector

# Import shared utilities from main script
from gemini_local_testing_kalman import (
    get_sensor_type,
    get_default_profile,
    process_color_frame,
    process_depth_frame,
    get_camera_intrinsics,
    calculate_3d_position,
    calculate_tilt,
    filter_nested_boxes_and_select,
    compute_line_metrics,
    NUM_VALVES,
)

try:
    from pyorbbecsdk import OBSensorType, OBAlignMode, OBFormat
    HAS_OBSENSORTYPE = True
    HAS_OBALIGNMODE = True
    HAS_OBFORMAT = True
except ImportError:
    HAS_OBSENSORTYPE = False
    HAS_OBALIGNMODE = False
    HAS_OBFORMAT = False


class TeeOutput:
    """Write to both stdout and a file."""
    def __init__(self, filepath: Path):
        self.terminal = sys.stdout
        self.file = open(filepath, 'w', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.file.write(message)
        self.file.flush()

    def flush(self):
        self.terminal.flush()
        self.file.flush()

    def close(self):
        if self.file and not self.file.closed:
            self.file.close()


def signal_handler(sig, frame):
    print("\n\n⚠️  Interrupted by user (Ctrl+C)")
    try:
        cv2.destroyAllWindows()
    except:
        pass
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Gemini Local Testing 2 - single frame capture, immediate results"
    )
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="YOLO model path")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output directory (default: gemini_local_testing_2/run_YYYYMMDD_HHMMSS)")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, signal_handler)

    base_dir = Path("gemini_local_testing_2")
    base_dir.mkdir(exist_ok=True)
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output) if args.output else base_dir / f"run_{run_timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = run_dir / "log.txt"
    tee = TeeOutput(log_path)
    sys.stdout = tee

    def _restore_stdout():
        sys.stdout = tee.terminal
        tee.close()
    atexit.register(_restore_stdout)

    print("="*80)
    print("GEMINI LOCAL TESTING 2 - Single Frame Capture")
    print("="*80)
    print(f"\n📁 Output: {run_dir}")
    print(f"📄 Log: {log_path}")

    # Initialize camera
    print("\n[1] Initializing Gemini camera...")
    context = Context()
    devices = context.query_devices()
    if not devices:
        print("❌ No Gemini camera found")
        return 1

    device = devices[0]
    print(f"✅ Found device: {device.get_device_info().get_name()}")

    pipeline = Pipeline(device)
    config = Config()

    # Color stream
    try:
        sensor_color = get_sensor_type(pipeline, 'OB_SENSOR_COLOR')
        profile_list = pipeline.get_stream_profile_list(sensor_color)
        color_profile = None
        if HAS_OBFORMAT and hasattr(OBFormat, 'RGB'):
            for w, h in [(1280, 800), (1920, 1080), (1280, 720), (640, 480)]:
                try:
                    color_profile = profile_list.get_video_stream_profile(w, h, OBFormat.RGB, 30)
                    print(f"✅ Found RGB profile: {w}x{h}")
                    break
                except:
                    continue
        if color_profile is None:
            color_profile = get_default_profile(profile_list)
        config.enable_stream(color_profile)
        print("✅ Color stream enabled")
    except Exception as e:
        print(f"❌ Color stream error: {e}")
        return 1

    # Depth stream
    try:
        sensor_depth = get_sensor_type(pipeline, 'OB_SENSOR_DEPTH')
        profile_list = pipeline.get_stream_profile_list(sensor_depth)
        config.enable_stream(get_default_profile(profile_list))
        print("✅ Depth stream enabled")
    except Exception as e:
        print(f"❌ Depth stream error: {e}")
        return 1

    try:
        if HAS_OBALIGNMODE:
            config.set_align_mode(OBAlignMode.D2C_SW_MODE)
    except:
        pass

    pipeline.start(config)

    try:
        depth_scale = device.get_depth_scale()
        if depth_scale == 0:
            depth_scale = 0.001
    except:
        depth_scale = 0.001

    intrinsics = get_camera_intrinsics(pipeline)
    fx, fy, cx, cy = intrinsics['fx'], intrinsics['fy'], intrinsics['cx'], intrinsics['cy']
    print(f"✅ Intrinsics: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")

    print("\n[2] Warming up camera...")
    for _ in range(5):
        pipeline.wait_for_frames(100)

    # Load YOLO
    print("\n[3] Loading YOLO model...")
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir if (script_dir / "models").exists() else script_dir.parent
    if args.model:
        model_path = Path(args.model)
        if not model_path.is_absolute():
            model_path = project_root / model_path
        yolo_model = YOLO(str(model_path))
    else:
        trained = project_root / "models" / "yolo11s_5valves_trained.pt"
        local_yolo = project_root / "models" / "yolo11s.pt"
        if trained.exists():
            yolo_model = YOLO(str(trained))
        elif local_yolo.exists():
            yolo_model = YOLO(str(local_yolo))
        else:
            yolo_model = YOLO('yolo11s.pt')
    print("✅ YOLO loaded")

    print("\n[4] Initializing Ellipse Detector...")
    ellipse_detector = AdvancedEllipseDetector()
    print("✅ Ready")

    # Capture single frame
    print("\n" + "="*80)
    print("CAPTURING 1 FRAME")
    print("="*80)

    for _ in range(20):
        frameset = pipeline.wait_for_frames(100)
        if frameset is None:
            continue
        color_frame = frameset.get_color_frame()
        depth_frame = frameset.get_depth_frame()
        if color_frame is None or depth_frame is None:
            continue

        rgb = process_color_frame(color_frame)
        depth = process_depth_frame(depth_frame, depth_scale)
        if rgb is None or depth is None:
            continue

        if depth.shape[:2] != rgb.shape[:2]:
            depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

        # Save capture
        rgb_path = run_dir / "capture_rgb.jpg"
        depth_path = run_dir / "capture_depth.npy"
        cv2.imwrite(str(rgb_path), rgb)
        np.save(str(depth_path), depth)
        print(f"✅ Saved: {rgb_path.name}")

        # YOLO detection
        print("\n[YOLO] Detecting valves...")
        results = yolo_model(rgb, conf=0.25, iou=0.7, max_det=15, verbose=False)
        raw_boxes = [(int(b.xyxy[0][0]), int(b.xyxy[0][1]), int(b.xyxy[0][2]), int(b.xyxy[0][3]), float(b.conf[0]))
                     for b in results[0].boxes]
        selected_boxes = filter_nested_boxes_and_select(raw_boxes)
        print(f"✅ Detected {len(selected_boxes)} valve(s)")

        if len(selected_boxes) == 0:
            print("⚠️  No valves found")
            pipeline.stop()
            return 1

        # Process each valve
        detections = []
        for valve_idx, (x1, y1, x2, y2, conf) in enumerate(selected_boxes):
            padding = 5
            roi = rgb[max(0, y1-padding):min(rgb.shape[0], y2+padding),
                      max(0, x1-padding):min(rgb.shape[1], x2+padding)]
            if roi.size == 0:
                continue

            ellipse_result, _ = ellipse_detector.detect(roi)
            if ellipse_result is None:
                continue

            roi_x1, roi_y1 = max(0, x1-padding), max(0, y1-padding)
            cx_full = ellipse_result.center[0] + roi_x1
            cy_full = ellipse_result.center[1] + roi_y1

            position_3d = calculate_3d_position(cx_full, cy_full, depth, fx, fy, cx, cy)
            if position_3d is None:
                position_3d = (0.0, 0.0, 0.0)

            tilt_deg, tilt_x_deg, tilt_y_deg = calculate_tilt(
                depth, cx_full, cy_full, ellipse_result.axes, ellipse_result.angle, fx, fy, cx, cy
            )

            detections.append({
                'center_3d': {'x': position_3d[0], 'y': position_3d[1], 'z': position_3d[2]},
                'tilt': {'total_deg': tilt_deg, 'x_deg': tilt_x_deg, 'y_deg': tilt_y_deg},
                'bbox': {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}
            })

        # Sort left to right
        detections.sort(key=lambda d: d['center_3d']['x'])

        # Line metrics
        centers_3d = [(d['center_3d']['x'], d['center_3d']['y'], d['center_3d']['z']) for d in detections]
        dists_m, line_rms_m, line_max_m = compute_line_metrics(centers_3d)

        # Build results
        results_data = []
        vis_image = rgb.copy()

        for idx, d in enumerate(detections, 1):
            c3d, tlt, bbox = d['center_3d'], d['tilt'], d['bbox']
            results_data.append({
                'Valve': f'V{idx}',
                'X_m': f"{c3d['x']:.4f}",
                'Y_m': f"{c3d['y']:.4f}",
                'Z_m': f"{c3d['z']:.4f}",
                'Tilt_deg': f"{tlt['total_deg']:.2f}",
                'Tilt_X_deg': f"{tlt['x_deg']:.2f}",
                'Tilt_Y_deg': f"{tlt['y_deg']:.2f}"
            })

            x1, y1 = int(bbox['x1']), int(bbox['y1'])
            x2, y2 = int(bbox['x2']), int(bbox['y2'])
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis_image, f"V{idx}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            X, Y, Z = c3d['x'], c3d['y'], c3d['z']
            if Z > 0.001:
                px = int(cx + X * fx / Z)
                py = int(cy + Y * fy / Z)
                if 0 <= px < vis_image.shape[1] and 0 <= py < vis_image.shape[0]:
                    center_pt = (px, py)
                else:
                    center_pt = ((x1 + x2) // 2, (y1 + y2) // 2)
            else:
                center_pt = ((x1 + x2) // 2, (y1 + y2) // 2)
            cv2.circle(vis_image, center_pt, 2, (0, 0, 255), -1)
            cv2.circle(vis_image, center_pt, 4, (0, 0, 255), 1)

        # LINE row
        line_row = {'Valve': 'LINE', 'X_m': '', 'Y_m': '', 'Z_m': '', 'Tilt_deg': '', 'Tilt_X_deg': '', 'Tilt_Y_deg': ''}
        for i, d in enumerate(dists_m):
            line_row[f'Dist_{i+1}_{i+2}_m'] = f"{d:.4f}"
        for i in range(len(dists_m), 4):
            line_row[f'Dist_{i+1}_{i+2}_m'] = ''
        line_row['Line_fit_RMS_mm'] = f"{line_rms_m * 1000:.2f}"
        line_row['Line_fit_max_mm'] = f"{line_max_m * 1000:.2f}"
        results_data.append(line_row)

        # Display & save
        print("\n" + "="*80)
        print("RESULTS")
        print("="*80)
        df = pd.DataFrame(results_data)
        print("\n" + df.to_string(index=False))

        csv_path = run_dir / f"results_{run_timestamp}.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n✅ Results saved to: {csv_path}")

        preview_path = run_dir / "preview.jpg"
        cv2.imwrite(str(preview_path), vis_image)
        print(f"✅ Preview saved to: {preview_path}")

        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)
        print(f"Valves detected: {len(detections)}")
        if len(detections) > 0:
            z_vals = [float(r['Z_m']) for r in results_data if r['Valve'].startswith('V')]
            tilt_vals = [float(r['Tilt_deg']) for r in results_data if r['Valve'].startswith('V')]
            print(f"Avg depth (Z): {np.mean(z_vals):.4f} m")
            print(f"Avg tilt: {np.mean(tilt_vals):.2f}°")
        if len(dists_m) > 0:
            print(f"Consecutive distances (m): " + ", ".join(f"{d:.4f}" for d in dists_m))
            print(f"Line fit RMS: {line_rms_m*1000:.2f} mm")
            print(f"Line fit max: {line_max_m*1000:.2f} mm")
        print("="*80)

        pipeline.stop()
        cv2.destroyAllWindows()
        return 0

    pipeline.stop()
    print("❌ Failed to capture frame")
    return 1


if __name__ == "__main__":
    sys.exit(main())

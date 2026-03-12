#!/usr/bin/env python3
"""
Gemini Local Testing Script
Captures N images from Gemini camera (default 10, use --frames to change) and processes them:
- Detects valves using YOLO11s
- Uses Advanced Ellipse Detector for center detection
- Gets depth from depth map
- Calculates tilt
- Applies Kalman filter to smooth measurements and remove outliers
- Shows final results in tabular format (X_m, Y_m, Z_m, Tilt_deg, Tilt_X_deg, Tilt_Y_deg)
"""

import argparse
import cv2
import numpy as np
import json
import time
import signal
import atexit
from pathlib import Path
from datetime import datetime
from pyorbbecsdk import Pipeline, Config, Context
from ultralytics import YOLO
import sys
from typing import List, Dict, Tuple, Optional
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from advanced_ellipse_detector import AdvancedEllipseDetector, EllipseParams
from valve_kalman_filter import ValveKalmanFilter, kalman_filter_valve_results

try:
    from pyorbbecsdk import OBSensorType, OBAlignMode, OBFormat, FormatConvertFilter, OBConvertFormat
    HAS_OBSENSORTYPE = True
    HAS_OBALIGNMODE = True
    HAS_OBFORMAT = True
    HAS_FORMAT_CONVERT = True
except ImportError:
    HAS_OBSENSORTYPE = False
    HAS_OBALIGNMODE = False
    HAS_OBFORMAT = False
    HAS_FORMAT_CONVERT = False
    FormatConvertFilter = None
    OBConvertFormat = None


def get_sensor_type(pipeline, sensor_name):
    """Get sensor type with fallbacks"""
    try:
        return getattr(pipeline, sensor_name)
    except AttributeError:
        if HAS_OBSENSORTYPE:
            sensor_map = {
                'OB_SENSOR_COLOR': 'COLOR_SENSOR',
                'OB_SENSOR_DEPTH': 'DEPTH_SENSOR',
            }
            mapped_name = sensor_map.get(sensor_name, sensor_name)
            try:
                return getattr(OBSensorType, mapped_name)
            except AttributeError:
                pass
    raise RuntimeError(f"Could not access {sensor_name}")


def get_default_profile(profile_list):
    """Get default profile with fallbacks"""
    try:
        if hasattr(profile_list, 'get_default_video_stream_profile'):
            return profile_list.get_default_video_stream_profile()
        elif hasattr(profile_list, 'get_profile'):
            return profile_list.get_profile(0)
        elif hasattr(profile_list, '__getitem__'):
            return profile_list[0]
    except:
        pass
    raise RuntimeError("Cannot access profiles")


def process_color_frame(color_frame):
    """Process color frame using official SDK approach"""
    if color_frame is None:
        return None
    
    try:
        width = color_frame.get_width()
        height = color_frame.get_height()
    except Exception as e:
        print(f"    ⚠️  Error getting frame dimensions: {e}")
        return None
    
    try:
        color_format = color_frame.get_format()
    except Exception as e:
        print(f"    ⚠️  Error getting frame format: {e}")
        return None
    
    data = np.asanyarray(color_frame.get_data())
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    try:
        # Handle different formats based on official SDK utils
        if HAS_OBFORMAT:
            if color_format == OBFormat.RGB:
                image = np.resize(data, (height, width, 3))
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            elif color_format == OBFormat.BGR:
                image = np.resize(data, (height, width, 3))
            elif color_format == OBFormat.YUYV:
                image = np.resize(data, (height, width, 2))
                image = cv2.cvtColor(image, cv2.COLOR_YUV2BGR_YUYV)
            elif color_format == OBFormat.MJPG:
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if image is None:
                    print(f"    ⚠️  Failed to decode MJPEG data")
                    return None
            elif color_format == OBFormat.UYVY:
                image = np.resize(data, (height, width, 2))
                image = cv2.cvtColor(image, cv2.COLOR_YUV2BGR_UYVY)
            elif color_format == OBFormat.I420:
                y = data[0:height * width].reshape((height, width))
                u = data[height * width:height * width + height * width // 4].reshape((height // 2, width // 2))
                v = data[height * width + height * width // 4:].reshape((height // 2, width // 2))
                u_resized = cv2.resize(u, (width, height))
                v_resized = cv2.resize(v, (width, height))
                yuv_image = cv2.merge([y, u_resized, v_resized])
                image = cv2.cvtColor(yuv_image, cv2.COLOR_YUV2BGR_I420)
            elif color_format == OBFormat.NV12:
                y = data[0:height * width].reshape((height, width))
                uv = data[height * width:].reshape((height // 2, width))
                uv_resized = cv2.resize(uv, (width, height))
                yuv_image = cv2.merge([y, uv_resized])
                image = cv2.cvtColor(yuv_image, cv2.COLOR_YUV2BGR_NV12)
            elif color_format == OBFormat.NV21:
                y = data[0:height * width].reshape((height, width))
                uv = data[height * width:].reshape((height // 2, width))
                uv_resized = cv2.resize(uv, (width, height))
                yuv_image = cv2.merge([y, uv_resized])
                image = cv2.cvtColor(yuv_image, cv2.COLOR_YUV2BGR_NV21)
            else:
                # Fallback: try to infer format from data size
                expected_size = width * height * 3
                if data.size == expected_size:
                    # Likely RGB
                    image = np.resize(data, (height, width, 3))
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                elif data.size < expected_size * 0.5:
                    # Likely MJPEG
                    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                    if image is None:
                        print(f"    ⚠️  Unsupported color format: {color_format}, size: {data.size}")
                        return None
                else:
                    print(f"    ⚠️  Unsupported color format: {color_format}, size: {data.size}")
                    return None
        else:
            # No OBFormat available - try basic processing
            expected_size = width * height * 3
            if data.size == expected_size:
                image = np.resize(data, (height, width, 3))
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            elif data.size < expected_size * 0.5:
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if image is None:
                    return None
            else:
                return None
    except Exception as e:
        print(f"    ⚠️  Color frame processing error: {e}, format: {color_format if 'color_format' in locals() else 'unknown'}")
        return None
    
    return image


def get_frame_format(frame):
    """Get frame format"""
    try:
        if hasattr(frame, 'get_format'):
            return frame.get_format()
        elif hasattr(frame, 'format'):
            return frame.format
    except:
        pass
    return None


def process_depth_frame(depth_frame, depth_scale):
    """Process depth frame using official SDK method"""
    if depth_frame is None:
        return None
    
    try:
        # Check format
        depth_format = depth_frame.get_format()
        if HAS_OBFORMAT and depth_format != OBFormat.Y16:
            print(f"    ⚠️  Depth format is not Y16: {depth_format}")
            # Continue anyway, might still work
        
        width = depth_frame.get_width()
        height = depth_frame.get_height()
        
        # Get depth data using frombuffer (official SDK method)
        depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
        depth_data = depth_data.reshape((height, width))
        
        # Convert to meters using depth scale
        depth_data = depth_data.astype(np.float32) * depth_scale
        
        # Filter invalid depths (MIN_DEPTH to MAX_DEPTH in mm, convert to meters)
        MIN_DEPTH_M = 0.020  # 20mm = 0.02m
        MAX_DEPTH_M = 10.0   # 10000mm = 10m
        depth_data = np.where((depth_data > MIN_DEPTH_M) & (depth_data < MAX_DEPTH_M), depth_data, 0)
        
        # Convert back to uint16 for consistency (in meters * 1000 to keep precision)
        depth_data = (depth_data * 1000).astype(np.uint16)  # Store as mm for compatibility
        
    except Exception as e:
        print(f"    ⚠️  Error processing depth frame: {e}")
        return None
    
    return depth_data


def get_camera_intrinsics(pipeline):
    """Get camera intrinsics"""
    try:
        camera_param = pipeline.get_camera_param()
        rgb_intrinsic = camera_param.rgb_intrinsic
        return {
            'fx': rgb_intrinsic.fx,
            'fy': rgb_intrinsic.fy,
            'cx': rgb_intrinsic.cx,
            'cy': rgb_intrinsic.cy
        }
    except:
        # Default values
        return {
            'fx': 611.71,
            'fy': 611.74,
            'cx': 639.72,
            'cy': 360.88
        }


def calculate_3d_position(cx_img, cy_img, depth_map, fx, fy, cx, cy):
    """Calculate 3D position from 2D image coordinates and depth (depth_map is in mm)"""
    # Get depth at ellipse center with ROI
    y, x = int(cy_img), int(cx_img)
    if 0 <= y < depth_map.shape[0] and 0 <= x < depth_map.shape[1]:
        depth_roi = depth_map[max(0, y-5):min(depth_map.shape[0], y+5), 
                              max(0, x-5):min(depth_map.shape[1], x+5)]
        depth_valid = depth_roi[depth_roi > 0]
        
        if len(depth_valid) == 0:
            return None
        
        # Depth is in mm, convert to meters
        Z = float(np.median(depth_valid)) / 1000.0  # Convert mm to meters
        
        # Convert to 3D using pinhole camera model
        X = (x - cx) * Z / fx
        Y = (y - cy) * Z / fy
        
        return (X, Y, Z)
    return None


def calculate_tilt(depth_map, cx_img, cy_img, ellipse_axes, ellipse_angle, fx, fy, cx, cy):
    """Calculate tilt angle from depth map around ellipse (depth_map is in mm)"""
    a, b = ellipse_axes[0] / 2, ellipse_axes[1] / 2  # Semi-axes
    angle_rad = np.deg2rad(ellipse_angle)
    
    points_3d = []
    for theta in np.linspace(0, 2*np.pi, 16):
        # Ellipse parametric equation in local coordinates
        x_local = a * np.cos(theta)
        y_local = b * np.sin(theta)
        
        # Rotate by ellipse angle
        x_rot = x_local * np.cos(angle_rad) - y_local * np.sin(angle_rad)
        y_rot = x_local * np.sin(angle_rad) + y_local * np.cos(angle_rad)
        
        # Convert to image coordinates
        x_img = int(cx_img + x_rot)
        y_img = int(cy_img + y_rot)
        
        # Get depth
        if 0 <= y_img < depth_map.shape[0] and 0 <= x_img < depth_map.shape[1]:
            d_mm = depth_map[y_img, x_img]
            if d_mm > 0:
                # Depth is in mm, convert to meters
                Z = float(d_mm) / 1000.0  # Convert mm to meters
                X = (x_img - cx) * Z / fx
                Y = (y_img - cy) * Z / fy
                points_3d.append([X, Y, Z])
    
    if len(points_3d) < 3:
        return 0.0, 0.0, 0.0
    
    # Fit plane using SVD
    points_array = np.array(points_3d)
    centroid = np.mean(points_array, axis=0)
    centered = points_array - centroid
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    normal = Vt[-1, :]
    
    if normal[2] < 0:
        normal = -normal
    normal = normal / np.linalg.norm(normal)
    
    # Calculate tilt
    tilt_deg = np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0)))
    tilt_x_deg = np.degrees(np.arctan2(normal[0], normal[2]))
    tilt_y_deg = np.degrees(np.arctan2(normal[1], normal[2]))
    
    return tilt_deg, tilt_x_deg, tilt_y_deg


def tilt_to_normal(tilt_deg: float, tilt_x_deg: float, tilt_y_deg: float) -> np.ndarray:
    """Convert tilt angles to unit normal vector for Kalman filter."""
    tilt_rad = np.deg2rad(tilt_deg)
    tilt_x_rad = np.deg2rad(tilt_x_deg)
    tilt_y_rad = np.deg2rad(tilt_y_deg)
    nz = np.cos(tilt_rad)
    nx = nz * np.tan(tilt_x_rad) if abs(np.cos(tilt_x_rad)) > 1e-8 else 0.0
    ny = nz * np.tan(tilt_y_rad) if abs(np.cos(tilt_y_rad)) > 1e-8 else 0.0
    n = np.array([nx, ny, nz], dtype=np.float64)
    norm = np.linalg.norm(n)
    if norm > 1e-8:
        n = n / norm
    else:
        n = np.array([0.0, 0.0, 1.0])
    return n


NUM_VALVES = 5


def _box_inside(a: tuple, b: tuple) -> bool:
    """True if box a is fully inside box b (a=inner, b=outer). a,b = (x1,y1,x2,y2)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    # Same box doesn't count as "inside"
    if (ax1, ay1, ax2, ay2) == (bx1, by1, bx2, by2):
        return False
    # a is inside b iff b fully contains a
    return bx1 <= ax1 and by1 <= ay1 and ax2 <= bx2 and ay2 <= by2


def filter_nested_boxes_and_select(boxes_list: list) -> list:
    """
    Remove inner boxes when nested (keep outer only).
    When box A is inside box B: remove A (inner), keep B (outer).
    Then select up to NUM_VALVES boxes, sorted left-to-right.
    """
    if not boxes_list:
        return []
    
    # Remove only boxes that are inside another (inner) - keep outer boxes
    outer = []
    for i, item in enumerate(boxes_list):
        box_a = item[:4]
        is_inner = False
        for j, other in enumerate(boxes_list):
            if i == j:
                continue
            box_b = other[:4]
            if _box_inside(box_a, box_b):
                # a is inside b: a is inner -> remove a, keep b (outer)
                is_inner = True
                break
        if not is_inner:
            outer.append(item)
    
    # Sort by center X (left to right)
    def center_x(item):
        x1, y1, x2, y2 = item[:4]
        return (x1 + x2) / 2
    
    outer.sort(key=center_x)
    
    # Take exactly NUM_VALVES (or fewer if we don't have enough)
    return outer[:NUM_VALVES]


def build_kalman_measurement(valve_id: int, position_3d: tuple, tilt_deg: float, tilt_x_deg: float,
                            tilt_y_deg: float, ellipse_result, bbox: tuple, conf: float) -> dict:
    """Build measurement dict for ValveKalmanFilter."""
    normal = tilt_to_normal(tilt_deg, tilt_x_deg, tilt_y_deg)
    return {
        "valve_id": valve_id,
        "center_3d": {"x": position_3d[0], "y": position_3d[1], "z": position_3d[2]},
        "tilt": {"total_deg": tilt_deg, "x_deg": tilt_x_deg, "y_deg": tilt_y_deg},
        "normal": {"x": normal[0], "y": normal[1], "z": normal[2]},
        "ellipse": {
            "center": [float(ellipse_result.center[0]), float(ellipse_result.center[1])],
            "axes": [float(ellipse_result.axes[0]), float(ellipse_result.axes[1])],
            "angle": float(ellipse_result.angle),
            "confidence": conf
        },
        "bbox": {"x1": bbox[0], "y1": bbox[1], "x2": bbox[2], "y2": bbox[3]}
    }


class TeeOutput:
    """Write to both stdout and a file."""
    def __init__(self, filepath: Path):
        self.terminal = sys.stdout
        self.file = open(filepath, 'w', encoding='utf-8')
        self.filepath = filepath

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
    """Handle Ctrl+C gracefully"""
    print("\n\n⚠️  Interrupted by user (Ctrl+C)")
    print("Cleaning up...")
    try:
        cv2.destroyAllWindows()
    except:
        pass
    sys.exit(1)


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Gemini Local Testing - valve detection with Kalman filter")
    parser.add_argument("--frames", "-f", type=int, default=10,
                        help="Number of frames to capture (default: 10). Use to compare runs: e.g. -f 5, -f 10, -f 15")
    args = parser.parse_args()
    num_captures = max(1, min(args.frames, 100))

    # Set up signal handler for Ctrl+C
    signal.signal(signal.SIGINT, signal_handler)

    # Per-run directory: gemini_local_testing/run_YYYYMMDD_HHMMSS_fN/
    # - captures/  : RGB and depth images
    # - results.csv, preview.jpg, log.txt at run root
    base_dir = Path("gemini_local_testing")
    base_dir.mkdir(exist_ok=True)
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / f"run_{run_timestamp}_f{num_captures}"
    run_dir.mkdir(parents=True, exist_ok=True)
    captures_dir = run_dir / "captures"
    captures_dir.mkdir(exist_ok=True)

    log_path = run_dir / "log.txt"
    tee = TeeOutput(log_path)
    sys.stdout = tee

    def _restore_stdout():
        sys.stdout = tee.terminal
        tee.close()
    atexit.register(_restore_stdout)

    print("="*80)
    print(f"GEMINI LOCAL TESTING - {num_captures} Frames with Kalman Filter")
    print("="*80)
    print(f"\n📁 Run directory: {run_dir}")
    print(f"📄 Log file: {log_path}")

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
    
    # Enable Color stream - try RGB format (official SDK uses OBFormat.RGB)
    try:
        sensor_color = get_sensor_type(pipeline, 'OB_SENSOR_COLOR')
        profile_list = pipeline.get_stream_profile_list(sensor_color)
        
        # Try to get RGB format profile (official SDK format name)
        color_profile = None
        try:
            if HAS_OBFORMAT and hasattr(OBFormat, 'RGB'):
                format_rgb = OBFormat.RGB
                # Try resolutions (Gemini 336L max is 1280x800)
                for width, height in [(1280, 800), (1920, 1080), (1280, 720), (640, 480)]:
                    try:
                        color_profile = profile_list.get_video_stream_profile(width, height, format_rgb, 30)
                        print(f"✅ Found RGB profile: {width}x{height}")
                        break
                    except:
                        # Try with height=0 (auto) as in official example
                        try:
                            color_profile = profile_list.get_video_stream_profile(width, 0, format_rgb, 30)
                            print(f"✅ Found RGB profile: {width}x(auto)")
                            break
                        except:
                            continue
        except Exception as e:
            print(f"  ⚠️  Could not get RGB profile: {e}")
        
        # Fallback: use default profile
        if color_profile is None:
            try:
                color_profile = profile_list.get_default_video_stream_profile()
                print("⚠️  Using default color profile")
            except:
                color_profile = get_default_profile(profile_list)
                print("⚠️  Using fallback default color profile")
        
        config.enable_stream(color_profile)
        print("✅ Color stream enabled")
    except Exception as e:
        print(f"❌ Color stream error: {e}")
        return 1
    
    # Enable Depth stream
    try:
        sensor_depth = get_sensor_type(pipeline, 'OB_SENSOR_DEPTH')
        profile_list = pipeline.get_stream_profile_list(sensor_depth)
        depth_profile = get_default_profile(profile_list)
        config.enable_stream(depth_profile)
        print("✅ Depth stream enabled")
    except Exception as e:
        print(f"❌ Depth stream error: {e}")
        return 1
    
    # Set alignment
    try:
        if HAS_OBALIGNMODE:
            config.set_align_mode(OBAlignMode.D2C_SW_MODE)
        else:
            align_mode = getattr(pipeline, 'OB_ALIGN_D2C_SW_MODE', None)
            if align_mode is not None:
                config.set_align_mode(align_mode)
    except:
        pass
    
    # Start pipeline
    pipeline.start(config)
    
    # Get depth scale
    try:
        depth_scale = device.get_depth_scale()
        if depth_scale == 0:
            depth_scale = 0.001  # Default: 1mm units
    except:
        depth_scale = 0.001  # Default: 1mm units
    
    # Get camera intrinsics
    intrinsics = get_camera_intrinsics(pipeline)
    fx, fy, cx, cy = intrinsics['fx'], intrinsics['fy'], intrinsics['cx'], intrinsics['cy']
    print(f"✅ Camera intrinsics: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
    print(f"✅ Depth scale: {depth_scale}")
    
    # Warm up
    print("\n[2] Warming up camera...")
    for _ in range(10):
        pipeline.wait_for_frames(100)
    
    # Load YOLO model
    print("\n[3] Loading YOLO11s model...")
    model_path = Path("models/best.pt")
    if not model_path.exists():
        print("⚠️  Trained model not found, using pretrained YOLO11s")
        yolo_model = YOLO('yolo11s.pt')
    else:
        yolo_model = YOLO(str(model_path))
    
    # Check device (YOLO automatically uses CPU if GPU not available)
    import torch
    device = 'CUDA' if torch.cuda.is_available() else 'CPU'
    print(f"✅ YOLO model loaded (using {device})")
    if device == 'CPU':
        print("   ℹ️  Running on CPU - inference will be slower but fully functional")
    
    # Initialize Advanced Ellipse Detector
    print("\n[4] Initializing Advanced Ellipse Detector...")
    ellipse_detector = AdvancedEllipseDetector()
    print("✅ Ellipse detector initialized")
    
    print(f"\n[5] Output: {run_dir} (captures in {captures_dir.name}/)")
    
    # Raw measurements per frame (for Kalman filtering)
    raw_measurements: List[List[dict]] = []
    
    # Capture and process images
    print("\n" + "="*80)
    print(f"CAPTURING {num_captures} IMAGES")
    print("="*80)
    print("Capturing automatically with 0.5s delay between frames...")
    print("Press 'q' in preview to quit early")
    print("="*80)
    
    capture_idx = 0
    
    last_capture_time = time.time()
    last_rgb = None
    last_intrinsics = (fx, fy, cx, cy)
    
    while capture_idx < num_captures:
        # Wait for frames
        frameset = pipeline.wait_for_frames(100)
        if frameset is None:
            continue
        
        # Process frames
        color_frame = frameset.get_color_frame()
        depth_frame = frameset.get_depth_frame()
        
        if color_frame is None or depth_frame is None:
            continue
        
        rgb = process_color_frame(color_frame)
        depth = process_depth_frame(depth_frame, depth_scale)
        
        if rgb is None or depth is None:
            continue
        
        # Resize depth to match RGB if needed
        if depth.shape[:2] != rgb.shape[:2]:
            depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        
        # Show preview
        preview = cv2.resize(rgb, (640, int(rgb.shape[0] * 640 / rgb.shape[1])))
        msg = f"Capture {capture_idx + 1}/{num_captures} - Q to quit"
        cv2.putText(preview, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Preview - Capturing frames", preview)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n⚠️  Quitting...")
            cv2.destroyAllWindows()
            pipeline.stop()
            return 1
        
        # Auto-capture: 0.5s delay between captures
        if time.time() - last_capture_time < 0.5:
            continue
        
        # Capture this frame
        last_capture_time = time.time()
        capture_idx += 1
        
        print(f"\n{'='*80}")
        print(f"CAPTURE {capture_idx}/{num_captures}")
        print(f"{'='*80}")
        
        print(f"  RGB: {rgb.shape}, Depth: {depth.shape}")
        
        # Save raw images to captures/
        capture_ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        rgb_path = captures_dir / f"capture_rgb_{capture_idx:02d}_{capture_ts}.jpg"
        depth_path = captures_dir / f"capture_depth_{capture_idx:02d}_{capture_ts}.npy"
        cv2.imwrite(str(rgb_path), rgb)
        np.save(str(depth_path), depth)
        print(f"  💾 Saved: {rgb_path.name}, {depth_path.name}")
        
        frame_measurements = []
        
        # Run YOLO detection
        print(f"\n  [YOLO] Detecting valves...")
        results = yolo_model(rgb, conf=0.25, iou=0.7, max_det=15, verbose=False)
        boxes = results[0].boxes
        
        # Build box list (x1,y1,x2,y2, conf)
        raw_boxes = []
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0])
            raw_boxes.append((x1, y1, x2, y2, conf))
        
        # Remove nested boxes (keep outer), select exactly 5
        selected_boxes = filter_nested_boxes_and_select(raw_boxes)
        
        print(f"  ✅ Detected {len(raw_boxes)} raw, {len(selected_boxes)} valve(s) after nesting removal (target: {NUM_VALVES})")
        
        if len(selected_boxes) == 0:
            print("  ⚠️  No valves after filtering, skipping frame")
            raw_measurements.append([])
            continue
        
        # Create visualization image (last frame used for final display)
        vis_image = rgb.copy()
        last_rgb = rgb  # Keep for final overlay
        last_intrinsics = (fx, fy, cx, cy)
        
        # First pass: collect all detections with their centers
        detections_with_centers = []
        
        for valve_idx, box_tuple in enumerate(selected_boxes):
            x1, y1, x2, y2, conf = box_tuple
            
            # Extract ROI
            padding = 5
            roi_x1 = max(0, x1 - padding)
            roi_y1 = max(0, y1 - padding)
            roi_x2 = min(rgb.shape[1], x2 + padding)
            roi_y2 = min(rgb.shape[0], y2 + padding)
            
            roi = rgb[roi_y1:roi_y2, roi_x1:roi_x2].copy()
            
            if roi.size == 0:
                continue
            
            # Run Advanced Ellipse Detector
            ellipse_result, intermediates = ellipse_detector.detect(roi)
            
            if ellipse_result is None:
                continue
            
            # Convert ROI coordinates to full image coordinates
            cx_full = ellipse_result.center[0] + roi_x1
            cy_full = ellipse_result.center[1] + roi_y1
            
            # Store detection info
            detections_with_centers.append({
                'valve_idx': valve_idx,
                'box': (x1, y1, x2, y2),
                'conf': conf,
                'roi': roi,
                'roi_offset': (roi_x1, roi_y1),
                'ellipse_result': ellipse_result,
                'center': (cx_full, cy_full)
            })
        
        # Sort detections from left to right based on center X coordinate
        detections_with_centers.sort(key=lambda d: d['center'][0])
        
        # Second pass: process sorted detections and build measurements
        for valve_id, detection in enumerate(detections_with_centers):
            x1, y1, x2, y2 = detection['box']
            conf = detection['conf']
            cx_full, cy_full = detection['center']
            ellipse_result = detection['ellipse_result']
            
            # Get 3D position from depth
            position_3d = calculate_3d_position(cx_full, cy_full, depth, fx, fy, cx, cy)
            if position_3d is None:
                position_3d = (0.0, 0.0, 0.0)
            
            # Calculate tilt
            tilt_deg, tilt_x_deg, tilt_y_deg = calculate_tilt(
                depth, cx_full, cy_full, ellipse_result.axes, ellipse_result.angle,
                fx, fy, cx, cy
            )
            
            # Build Kalman measurement (valve_id = sorted index 0, 1, 2, ...)
            meas = build_kalman_measurement(valve_id, position_3d, tilt_deg, tilt_x_deg, tilt_y_deg,
                                            ellipse_result, (x1, y1, x2, y2), conf)
            frame_measurements.append(meas)
        
        raw_measurements.append(frame_measurements)
        print(f"  ✅ Processed {len(frame_measurements)} valve(s)")
    
    # Close preview window
    cv2.destroyAllWindows()
    
    # Stop pipeline
    pipeline.stop()
    print("\n✅ Camera stopped")
    
    # Apply Kalman filter
    print("\n" + "="*80)
    print("APPLYING KALMAN FILTER")
    print("="*80)
    
    if not raw_measurements or all(len(m) == 0 for m in raw_measurements):
        print("⚠️  No measurements to filter")
        return 1
    
    filtered_valves = kalman_filter_valve_results(raw_measurements)
    
    if not filtered_valves:
        print("⚠️  No valves after Kalman filtering")
        return 1
    
    # Sort filtered valves by X (left to right)
    filtered_valves.sort(key=lambda v: v["center_3d"]["x"])
    
    # Build results_data from filtered output (only requested columns)
    results_data = []
    vis_image = last_rgb.copy()
    fx, fy, cx, cy = last_intrinsics
    
    for sorted_idx, v in enumerate(filtered_valves, 1):
        c3d = v["center_3d"]
        tlt = v["tilt"]
        bbox = v["bbox"]
        
        results_data.append({
            'X_m': f"{c3d['x']:.4f}",
            'Y_m': f"{c3d['y']:.4f}",
            'Z_m': f"{c3d['z']:.4f}",
            'Tilt_deg': f"{tlt['total_deg']:.2f}",
            'Tilt_X_deg': f"{tlt['x_deg']:.2f}",
            'Tilt_Y_deg': f"{tlt['y_deg']:.2f}"
        })
        
        # Draw on visualization: always draw bbox and label
        x1, y1 = int(bbox['x1']), int(bbox['y1'])
        x2, y2 = int(bbox['x2']), int(bbox['y2'])
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis_image, f"V{sorted_idx}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Center: use 3D projection when valid, else bbox center
        X, Y, Z = c3d['x'], c3d['y'], c3d['z']
        if Z > 0.001:
            px = int(cx + X * fx / Z)
            py = int(cy + Y * fy / Z)
            if 0 <= px < vis_image.shape[1] and 0 <= py < vis_image.shape[0]:
                center_pt = (px, py)
            else:
                center_pt = ((x1 + x2) // 2, (y1 + y2) // 2)  # fallback
        else:
            center_pt = ((x1 + x2) // 2, (y1 + y2) // 2)
        cv2.circle(vis_image, center_pt, 2, (0, 0, 255), -1)
        cv2.circle(vis_image, center_pt, 4, (0, 0, 255), 1)
    
    print(f"✅ Kalman filter applied to {sum(len(m) for m in raw_measurements)} raw measurements")
    print(f"✅ Output: {len(filtered_valves)} valves (left-to-right sorted)")
    
    # Display results table
    print("\n" + "="*80)
    print("RESULTS TABLE")
    print("="*80)
    
    if len(results_data) == 0:
        print("⚠️  No results to display")
        return 1
    
    # Create DataFrame
    df = pd.DataFrame(results_data)
    
    # Display table
    print("\n" + df.to_string(index=False))
    
    # Save to CSV
    csv_path = run_dir / "results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Results saved to: {csv_path}")
    
    # Show preview image with results
    print("\n" + "="*80)
    print("PREVIEW IMAGE")
    print("="*80)
    print("Press any key in the preview window to close (or wait 10 seconds)")
    print("Press 'q' or ESC to close immediately")
    print("Press Ctrl+C in terminal to force quit")
    
    # Resize for display if too large
    display_image = vis_image.copy()
    max_display_width = 1280
    if display_image.shape[1] > max_display_width:
        scale = max_display_width / display_image.shape[1]
        new_height = int(display_image.shape[0] * scale)
        display_image = cv2.resize(display_image, (max_display_width, new_height))
    
    cv2.imshow("Results Preview", display_image)
    cv2.setWindowProperty("Results Preview", cv2.WND_PROP_TOPMOST, 1)  # Bring to front
    
    # Wait for key with timeout (10 seconds)
    start_time = time.time()
    timeout = 10  # seconds
    
    while True:
        key = cv2.waitKey(100) & 0xFF  # Check every 100ms
        
        if key != 255:  # Key pressed
            break
        
        if key == ord('q') or key == 27:  # 'q' or ESC
            break
        
        # Check timeout
        if time.time() - start_time > timeout:
            print(f"\n  ⏱️  Timeout ({timeout}s) - closing preview window")
            break
        
        # Check if window was closed
        try:
            if cv2.getWindowProperty("Results Preview", cv2.WND_PROP_VISIBLE) < 1:
                break
        except:
            break
    
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # Ensure window is destroyed
    
    # Save preview image
    preview_path = run_dir / "preview.jpg"
    cv2.imwrite(str(preview_path), vis_image)
    print(f"✅ Preview image saved to: {preview_path}")
    
    # Summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"Frames captured: {num_captures}")
    print(f"Total valves detected: {len(results_data)}")
    if len(results_data) > 0:
        z_values = [float(r['Z_m']) for r in results_data]
        tilt_values = [float(r['Tilt_deg']) for r in results_data]
        print(f"Average depth (Z): {np.mean(z_values):.4f} m")
        print(f"Average tilt: {np.mean(tilt_values):.2f}°")
    print("="*80)
    print(f"\n✅ All outputs saved to: {run_dir}")
    print(f"   - captures/ : RGB and depth images")
    print(f"   - results.csv, preview.jpg, log.txt")
    print("="*80)

    return 0


if __name__ == "__main__":
    sys.exit(main())


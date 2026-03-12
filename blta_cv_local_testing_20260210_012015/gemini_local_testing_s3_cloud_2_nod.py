#!/usr/bin/env python3
"""
Gemini Local Testing Script
Captures N images from Gemini camera (default 10, use --frames to change) and processes them:
- Detects valves using YOLO11s
- Uses Advanced Ellipse Detector for center detection
- Gets depth from depth map
- Calculates tilt
- Applies Kalman filter to smooth measurements and remove outliers
- Shows final results in tabular format (X_mm, Y_mm, Z_mm, Tilt_deg, Tilt_X_deg, Tilt_Y_deg)
- Adds line metrics: consecutive valve distances (Dist_1_2_mm, ...) and regression line fit error (Line_fit_RMS_mm)
"""

import argparse
import cv2
import numpy as np
import time
import signal
import warnings
import atexit
from pathlib import Path
from datetime import datetime
from pyorbbecsdk import Pipeline, Config, Context
from ultralytics import YOLO
import sys
from typing import List, Tuple, Optional
import pandas as pd
from pyorbbecsdk import OBPropertyID

sys.path.insert(0, str(Path(__file__).parent))
from advanced_ellipse_detector import AdvancedEllipseDetector, EllipseParams
from valve_kalman_filter import ValveKalmanFilter, kalman_filter_valve_results

try:
    import boto3
    HAS_BOTO3 = True
except ImportError:
    HAS_BOTO3 = False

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
        print(f"    \u26a0\ufe0f  Error getting frame dimensions: {e}")
        return None
    
    try:
        color_format = color_frame.get_format()
    except Exception as e:
        print(f"    \u26a0\ufe0f  Error getting frame format: {e}")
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
                    print(f"    \u26a0\ufe0f  Failed to decode MJPEG data")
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
                        print(f"    \u26a0\ufe0f  Unsupported color format: {color_format}, size: {data.size}")
                        return None
                else:
                    print(f"    \u26a0\ufe0f  Unsupported color format: {color_format}, size: {data.size}")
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
        print(f"    \u26a0\ufe0f  Color frame processing error: {e}, format: {color_format if 'color_format' in locals() else 'unknown'}")
        return None
    
    return image


def process_depth_frame(depth_frame, depth_scale):
    """Process depth frame using official SDK method"""
    if depth_frame is None:
        return None
    
    try:
        # Check format
        depth_format = depth_frame.get_format()
        if HAS_OBFORMAT and depth_format != OBFormat.Y16:
            print(f"    \u26a0\ufe0f  Depth format is not Y16: {depth_format}")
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
        print(f"    \u26a0\ufe0f  Error processing depth frame: {e}")
        return None
    
    return depth_data


# --- Depth filter pipeline: Decimation -> Spatial -> Temporal -> Hole Filling ---
# For shiny surfaces (LRM on, Laser Level 3). Order matters.

def decimate_depth(depth: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Step 1: Decimation / noise reduction via small median (downsample noise)."""
    #if depth is None or depth.size == 0:
        #return depth
    #if kernel_size % 2 == 0:
       # kernel_size += 1
    return depth


def spatial_filter_depth(depth: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Step 2: Spatial filter - fill holes within the same frame using neighborhood median."""
    if depth is None or depth.size == 0:
        return depth
    if kernel_size % 2 == 0:
        kernel_size += 1
    out = depth.copy()
    invalid = (depth == 0)
    if not np.any(invalid):
        return out
    med = cv2.medianBlur(depth, kernel_size)
    fill_mask = invalid & (med > 0)
    out[fill_mask] = med[fill_mask]
    return out


def hole_fill_depth(depth: np.ndarray, max_kernel: int = 9) -> np.ndarray:
    """Step 4: Hole filling - last resort for remaining invalid pixels.
    Uses morphological close (dilate then erode) which supports uint16 natively,
    preserving full 16-bit depth precision."""
    if depth is None or depth.size == 0:
        return depth
    out = depth.copy()
    invalid = (depth == 0)
    for k in range(3, max_kernel + 1, 2):
        if not np.any(invalid):
            break
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        closed = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
        filled = invalid & (closed > 0)
        out[filled] = closed[filled]
        invalid = (out == 0)
    return out


DEPTH_ACC_FRAMES = 5


def apply_depth_filter_pipeline(
    pipeline,
    depth_scale,
    initial_depth=None,
    num_temporal_frames: int = DEPTH_ACC_FRAMES,
):
    """
    Apply full filter sequence: Decimation -> Spatial (per frame) -> Temporal (median over frames) -> Hole Filling.
    Returns (depth_filtered_uint16, num_frames_used).
    """
    depth_stack = []
    target_shape = None

    if initial_depth is not None:
        d = decimate_depth(initial_depth)
        d = spatial_filter_depth(d)
        depth_stack.append(d.astype(np.float32))
        target_shape = initial_depth.shape[:2]

    max_attempts = num_temporal_frames * 3
    for _ in range(max_attempts):
        if len(depth_stack) >= num_temporal_frames:
            break
        frameset = pipeline.wait_for_frames(100)
        if frameset is None:
            continue
        depth_frame = frameset.get_depth_frame()
        if depth_frame is None:
            continue
        d = process_depth_frame(depth_frame, depth_scale)
        if d is None:
            continue
        if target_shape is None:
            target_shape = d.shape[:2]
        if d.shape[:2] != target_shape:
            continue
        d = decimate_depth(d)
        d = spatial_filter_depth(d)
        depth_stack.append(d.astype(np.float32))

    if not depth_stack:
        return None, 0

    stack = np.stack(depth_stack, axis=0)
    stack[stack == 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        fused = np.nanmedian(stack, axis=0)
    fused = np.nan_to_num(fused, nan=0.0).astype(np.uint16)

    fused = hole_fill_depth(fused)
    return fused, len(depth_stack)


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
    """Calculate 3D position from 2D image coordinates and depth (depth_map is in mm).
    Uses center pixel depth when valid; falls back to adaptive ROI median."""
    iy, ix = int(round(cy_img)), int(round(cx_img))
    if not (0 <= iy < depth_map.shape[0] and 0 <= ix < depth_map.shape[1]):
        return None

    center_depth = float(depth_map[iy, ix])
    if center_depth > 0 and center_depth < 50000:
        Z_mm = center_depth
    else:
        for half_size in (5, 10, 15):
            roi = depth_map[max(0, iy - half_size):min(depth_map.shape[0], iy + half_size),
                            max(0, ix - half_size):min(depth_map.shape[1], ix + half_size)]
            valid = roi[roi > 0]
            if len(valid) >= 3:
                Z_mm = float(np.median(valid))
                break
        else:
            return None

    Z = Z_mm / 1000.0
    X = (cx_img - cx) * Z / fx
    Y = (cy_img - cy) * Z / fy
    return (X, Y, Z)


def _local_depth_median(depth_map, y, x, half=1):
    """Get median of valid depths in a small patch around (y, x)."""
    y0, y1 = max(0, y - half), min(depth_map.shape[0], y + half + 1)
    x0, x1 = max(0, x - half), min(depth_map.shape[1], x + half + 1)
    patch = depth_map[y0:y1, x0:x1]
    valid = patch[patch > 0]
    if len(valid) == 0:
        return 0.0
    return float(np.median(valid))


def calculate_tilt(depth_map, cx_img, cy_img, ellipse_axes, ellipse_angle, fx, fy, cx, cy):
    """Calculate tilt angle from depth map around ellipse (depth_map is in mm).
    Uses local median depth at each rim point and MAD outlier rejection before SVD."""
    a, b = ellipse_axes[0] / 2, ellipse_axes[1] / 2
    angle_rad = np.deg2rad(ellipse_angle)

    points_3d = []
    for theta in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        x_local = a * np.cos(theta)
        y_local = b * np.sin(theta)
        x_rot = x_local * np.cos(angle_rad) - y_local * np.sin(angle_rad)
        y_rot = x_local * np.sin(angle_rad) + y_local * np.cos(angle_rad)
        x_img = int(round(cx_img + x_rot))
        y_img = int(round(cy_img + y_rot))

        if 0 <= y_img < depth_map.shape[0] and 0 <= x_img < depth_map.shape[1]:
            d_mm = _local_depth_median(depth_map, y_img, x_img, half=1)
            if d_mm > 0:
                Z = d_mm / 1000.0
                X = (x_img - cx) * Z / fx
                Y = (y_img - cy) * Z / fy
                points_3d.append([X, Y, Z])

    if len(points_3d) < 4:
        return 0.0, 0.0, 0.0

    points_array = np.array(points_3d)

    # MAD outlier rejection on Z before plane fit
    z_vals = points_array[:, 2]
    med_z = np.median(z_vals)
    mad = np.median(np.abs(z_vals - med_z))
    if mad > 1e-6:
        threshold = 3.0 * mad / 0.6745
        inliers = np.abs(z_vals - med_z) < threshold
        points_array = points_array[inliers]

    if len(points_array) < 4:
        return 0.0, 0.0, 0.0

    centroid = np.mean(points_array, axis=0)
    centered = points_array - centroid
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    normal = Vt[-1, :]

    if normal[2] < 0:
        normal = -normal
    normal = normal / np.linalg.norm(normal)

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
# Padding around YOLO bbox for ellipse ROI (avoids "angular coverage too low")
ROI_PADDING_PX = 35


def _box_inside(a: tuple, b: tuple, tol: int = 2) -> bool:
    """True if box a is fully inside box b (a=inner, b=outer). a,b = (x1,y1,x2,y2)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    if (ax1, ay1, ax2, ay2) == (bx1, by1, bx2, by2):
        return False
    return bx1 <= ax1 + tol and by1 <= ay1 + tol and ax2 <= bx2 + tol and ay2 <= by2 + tol


def _box_iou(a: tuple, b: tuple) -> float:
    """Intersection over Union for boxes (x1,y1,x2,y2). Returns 0 if no overlap."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def filter_nested_boxes_and_select(boxes_list: list) -> list:
    """
    Remove inner/nested and overlapping duplicate boxes.
    1) Remove boxes fully inside another (keep outer).
    2) When IoU > 0.5, keep larger box (drop duplicate of same valve).
    3) Sort left-to-right, take up to NUM_VALVES.
    """
    if not boxes_list:
        return []
    
    outer = []
    for i, item in enumerate(boxes_list):
        box_a = item[:4]
        is_inner = False
        for j, other in enumerate(boxes_list):
            if i == j:
                continue
            box_b = other[:4]
            if _box_inside(box_a, box_b):
                is_inner = True
                break
        if not is_inner:
            outer.append(item)
    
    # IoU-based dedup: high IoU = same valve, keep larger box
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
                else:
                    skip.add(j)
    deduped = [outer[i] for i in range(len(outer)) if i not in skip]
    
    def center_x(item):
        x1, y1, x2, y2 = item[:4]
        return (x1 + x2) / 2
    
    deduped.sort(key=center_x)
    return deduped[:NUM_VALVES]


def compute_line_metrics(centers_3d: List[Tuple[float, float, float]]
                        ) -> Tuple[List[float], float, float]:
    """
    Compute consecutive valve distances and 3D line fit error.
    centers_3d: list of (x, y, z) in meters, ordered left-to-right.
    Returns: (distances_m, line_fit_rms_m, line_fit_max_m)
    """
    n = len(centers_3d)
    if n < 2:
        return [], 0.0, 0.0

    distances_m = []
    for i in range(n - 1):
        p0 = np.array(centers_3d[i])
        p1 = np.array(centers_3d[i + 1])
        d = float(np.linalg.norm(p1 - p0))
        distances_m.append(d)

    pts = np.array(centers_3d, dtype=float)
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid
    _, _, Vt = np.linalg.svd(centered)
    direction = Vt[0]

    residuals_m = []
    for p in pts:
        t = np.dot(p - centroid, direction)
        proj = centroid + t * direction
        resid = np.linalg.norm(p - proj)
        residuals_m.append(resid)

    rms_m = float(np.sqrt(np.mean(np.array(residuals_m) ** 2)))
    max_m = float(max(residuals_m))
    return distances_m, rms_m, max_m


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


def upload_run_to_s3(bucket: str, prefix: str, csv_path: Path, preview_path: Path, collated_path: Path) -> bool:
    """Upload only the run results CSV, preview image, and collated_results.csv to S3."""
    if not HAS_BOTO3:
        print("\u26a0\ufe0f  S3 upload skipped: boto3 not installed (pip install boto3)")
        return False
    try:
        s3 = boto3.client("s3")
        prefix = prefix.rstrip("/")
        run_name = csv_path.parent.name
        uploaded = 0
        if csv_path.exists():
            s3.upload_file(str(csv_path), bucket, f"{prefix}/{run_name}/{csv_path.name}")
            uploaded += 1
        if preview_path.exists():
            s3.upload_file(str(preview_path), bucket, f"{prefix}/{run_name}/{preview_path.name}")
            uploaded += 1
        if collated_path.exists():
            s3.upload_file(str(collated_path), bucket, f"{prefix}/collated_results.csv")
            uploaded += 1
        print(f"\u2705 Uploaded to s3://{bucket}/{prefix}/ (CSV, preview, collated)")
        return True
    except Exception as e:
        print(f"\u26a0\ufe0f  S3 upload failed: {e}")
        return False


def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully"""
    print("\n\n\u26a0\ufe0f  Interrupted by user (Ctrl+C)")
    print("Cleaning up...")
    try:
        cv2.destroyAllWindows()
    except:
        pass
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Gemini Local Testing - valve detection with Kalman filter")
    parser.add_argument("--frames", "-f", type=int, default=30,
                        help="Number of frames to capture (default: 30)")
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="YOLO model path (default: models/yolo11s_5valves_trained.pt, then models/yolo11s.pt)")
    parser.add_argument("--s3-bucket", type=str, default="blta-cv",
                        help="Upload results to this S3 bucket after run (optional)")
    parser.add_argument("--s3-prefix", type=str, default="gemini-runs",
                        help="S3 key prefix (default: gemini-runs)")
    args = parser.parse_args()
    num_captures = max(1, min(args.frames, 100))

    print("\n--- Run Configuration ---")
    while True:
        try:
            valve_number = int(input("  Valve number / config ID: "))
            break
        except (ValueError, EOFError):
            print("  Please enter a valid integer.")
    while True:
        try:
            camera_height_mm = float(input("  Camera height (mm): "))
            break
        except (ValueError, EOFError):
            print("  Please enter a valid number.")
    while True:
        try:
            camera_distance_mm = float(input("  Camera distance (mm): "))
            break
        except (ValueError, EOFError):
            print("  Please enter a valid number.")
    print("---")

    print(f"Run tags: valve_number={valve_number}, camera_height={camera_height_mm} mm, camera_distance={camera_distance_mm} mm, frames={num_captures}")

    # Set up signal handler for Ctrl+C
    signal.signal(signal.SIGINT, signal_handler)

    # Per-run directory: gemini_local_testing/run_YYYYMMDD_HHMMSS_fN/
    # - captures/  : RGB and depth images
    # - results_YYYYMMDD_HHMMSS.csv, preview.jpg, log.txt at run root
    base_dir = Path("gemini_local_testing_2402")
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
    print(f"Depth filter pipeline: Decimation -> Spatial -> Temporal ({DEPTH_ACC_FRAMES} frames) -> Hole Filling")
    print(f"\n\U0001f4c1 Run directory: {run_dir}")
    print(f"\U0001f4c4 Log file: {log_path}")

    # Initialize camera
    print("\n[1] Initializing Gemini camera...")
    context = Context()
    devices = context.query_devices()
    
    if not devices:
        print("\u274c No Gemini camera found")
        return 1
    
    device = devices[0]
    print(f"\u2705 Found device: {device.get_device_info().get_name()}")
    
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
                for width, height in [(1280, 800), (1280, 720), (1920, 1080), (640, 480)]:
                    try:
                        color_profile = profile_list.get_video_stream_profile(width, height, format_rgb, 30)
                        print(f"\u2705 Found RGB profile: {width}x{height}")
                        break
                    except:
                        # Try with height=0 (auto) as in official example
                        try:
                            color_profile = profile_list.get_video_stream_profile(width, 0, format_rgb, 30)
                            print(f"\u2705 Found RGB profile: {width}x(auto)")
                            break
                        except:
                            continue
        except Exception as e:
            print(f"  \u26a0\ufe0f  Could not get RGB profile: {e}")
        
        # Fallback: use default profile
        if color_profile is None:
            try:
                color_profile = profile_list.get_default_video_stream_profile()
                print("\u26a0\ufe0f  Using default color profile")
            except:
                color_profile = get_default_profile(profile_list)
                print("\u26a0\ufe0f  Using fallback default color profile")
        
        config.enable_stream(color_profile)
        print("\u2705 Color stream enabled")
    except Exception as e:
        print(f"\u274c Color stream error: {e}")
        return 1
    
    # Enable Depth stream
    try:
        sensor_depth = get_sensor_type(pipeline, 'OB_SENSOR_DEPTH')
        profile_list = pipeline.get_stream_profile_list(sensor_depth)
        depth_profile = get_default_profile(profile_list)
        config.enable_stream(depth_profile)
        print("\u2705 Depth stream enabled")
    except Exception as e:
        print(f"\u274c Depth stream error: {e}")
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
    
    try:
        print("\n🔧 Applying Depth Hardware Settings...")

    # Turn OFF SDK post filtering
        device.set_bool_property(
            OBPropertyID.OB_PROP_DEPTH_POSTFILTER_BOOL,
            False
        )

    # Disable depth auto exposure
        device.set_bool_property(
            OBPropertyID.OB_PROP_DEPTH_AUTO_EXPOSURE_BOOL,
            False
        )

    # Set manual depth exposure (try 1500 first)
        device.set_int_property(
            OBPropertyID.OB_PROP_DEPTH_EXPOSURE_INT,
            1700
        )

    # 🔥 Set Depth Gain (you asked this specifically)
        device.set_int_property(
            OBPropertyID.OB_PROP_DEPTH_GAIN_INT,
            6
        )

    # Laser power level (range depends on model, usually 0–8)
        device.set_int_property(
            OBPropertyID.OB_PROP_LASER_ENERGY_LEVEL_INT,
            3
        )

    except Exception as e:
        print("⚠ Could not apply some hardware properties:", e)
    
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
    print(f"\u2705 Camera intrinsics: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
    print(f"\u2705 Depth scale: {depth_scale}")
    
    # Warm up
    print("\n[2] Warming up camera...")
    for _ in range(30):
        pipeline.wait_for_frames(100)
    
    # Load YOLO model (resolve path relative to project root)
    print("\n[3] Loading YOLO11s model...")
    script_dir = Path(__file__).resolve().parent
    # Project root: script may be in project root or in scripts/ subdir
    project_root = script_dir if (script_dir / "models").exists() else script_dir.parent
    if args.model:
        model_path = Path(args.model)
        if not model_path.is_absolute():
            model_path = project_root / model_path
        yolo_model = YOLO(str(model_path))
    else:
        trained = project_root / "models" / "yolo11s_5valves_trained.pt"
        local_yolo11s = project_root / "models" / "yolo11s.pt"
        if trained.exists():
            yolo_model = YOLO(str(trained))
        elif local_yolo11s.exists():
            print(f"\u26a0\ufe0f  Trained model not found, using local {local_yolo11s.name}")
            yolo_model = YOLO(str(local_yolo11s))
        else:
            print("\u26a0\ufe0f  No local model found, using pretrained YOLO11s (may download if not cached)")
            yolo_model = YOLO('yolo11s.pt')
    
    import torch
    infer_device = 'CUDA' if torch.cuda.is_available() else 'CPU'
    print(f"\u2705 YOLO model loaded (using {infer_device})")
    if infer_device == 'CPU':
        print("   \u2139\ufe0f  Running on CPU - inference will be slower but fully functional")
    
    # Initialize Advanced Ellipse Detector
    print("\n[4] Initializing Advanced Ellipse Detector...")
    ellipse_detector = AdvancedEllipseDetector()
    print("\u2705 Ellipse detector initialized")
    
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

        color_frame = frameset.get_color_frame()
        if color_frame is None:
            continue

        rgb = process_color_frame(color_frame)
        if rgb is None:
            continue

        # Show preview
        preview = cv2.resize(rgb, (640, int(rgb.shape[0] * 640 / rgb.shape[1])))
        msg = f"Capture {capture_idx + 1}/{num_captures} - Q to quit"
        cv2.putText(preview, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Preview - Capturing frames", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n\u26a0\ufe0f  Quitting...")
            cv2.destroyAllWindows()
            pipeline.stop()
            return 1

        # Auto-capture: 0.5s delay between captures
        if time.time() - last_capture_time < 0.5:
            continue

        # Capture this frame
        last_capture_time = time.time()
        capture_idx += 1

        # Depth: Decimation -> Spatial -> Temporal -> Hole Filling
        initial_depth = None
        depth_frame = frameset.get_depth_frame()
        if depth_frame is not None:
            initial_depth = process_depth_frame(depth_frame, depth_scale)

        depth, n_depth_frames = apply_depth_filter_pipeline(
            pipeline, depth_scale, initial_depth, num_temporal_frames=DEPTH_ACC_FRAMES
        )

        if depth is None:
            print(f"  \u26a0\ufe0f  Could not get depth, skipping frame")
            raw_measurements.append([])
            continue

        # Resize depth to match RGB if needed
        if depth.shape[:2] != rgb.shape[:2]:
            depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

        print(f"\n{'='*80}")
        print(f"CAPTURE {capture_idx}/{num_captures} (depth: {n_depth_frames} frames, Dec->Spatial->Temporal->HoleFill)")
        print(f"{'='*80}")

        print(f"  RGB: {rgb.shape}, Depth: {depth.shape}")
        
        # Save raw images to captures/
        capture_ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        rgb_path = captures_dir / f"capture_rgb_{capture_idx:02d}_{capture_ts}.jpg"
        depth_path = captures_dir / f"capture_depth_{capture_idx:02d}_{capture_ts}.npy"
        cv2.imwrite(str(rgb_path), rgb)
        np.save(str(depth_path), depth)
        print(f"  \U0001f4be Saved: {rgb_path.name}, {depth_path.name}")
        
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
        
        print(f"  \u2705 Detected {len(raw_boxes)} raw, {len(selected_boxes)} valve(s) after nesting removal (target: {NUM_VALVES})")
        
        if len(selected_boxes) == 0:
            print("  \u26a0\ufe0f  No valves after filtering, skipping frame")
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

            # Extract ROI with padding so ellipse rim stays inside (avoids angular coverage too low)
            pad = ROI_PADDING_PX
            roi_x1 = max(0, x1 - pad)
            roi_y1 = max(0, y1 - pad)
            roi_x2 = min(rgb.shape[1], x2 + pad)
            roi_y2 = min(rgb.shape[0], y2 + pad)
            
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
        print(f"  \u2705 Processed {len(frame_measurements)} valve(s)")
    
    # Close preview window
    cv2.destroyAllWindows()
    
    # Stop pipeline
    pipeline.stop()
    print("\n\u2705 Camera stopped")
    
    # Apply Kalman filter
    print("\n" + "="*80)
    print("APPLYING KALMAN FILTER")
    print("="*80)
    
    if not raw_measurements or all(len(m) == 0 for m in raw_measurements):
        print("\u26a0\ufe0f  No measurements to filter")
        return 1
    
    filtered_valves = kalman_filter_valve_results(raw_measurements)
    
    if not filtered_valves:
        print("\u26a0\ufe0f  No valves after Kalman filtering")
        return 1
    
    # Sort filtered valves by X (left to right)
    filtered_valves.sort(key=lambda v: v["center_3d"]["x"])

    centers_3d = [(v["center_3d"]["x"], v["center_3d"]["y"], v["center_3d"]["z"]) for v in filtered_valves]
    dists_m, line_rms_m, line_max_m = compute_line_metrics(centers_3d)

    results_data = []
    if last_rgb is None:
        print("\u26a0\ufe0f  No successful frame captured for visualization")
        return 1
    vis_image = last_rgb.copy()
    fx, fy, cx, cy = last_intrinsics

    for sorted_idx, v in enumerate(filtered_valves, 1):
        c3d = v["center_3d"]
        tlt = v["tilt"]
        bbox = v["bbox"]

        dist_camera_m = np.sqrt(c3d['x']**2 + c3d['y']**2 + c3d['z']**2)
        dist_camera_mm = dist_camera_m * 1000
        results_data.append({
            'Valve': f"V{sorted_idx}",
            'X_mm': f"{c3d['x'] * 1000:.2f}",
            'Y_mm': f"{c3d['y'] * 1000:.2f}",
            'Z_mm': f"{c3d['z'] * 1000:.2f}",
            'Dist_camera_mm': f"{dist_camera_mm:.2f}",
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

    line_row = {
        'Valve': 'LINE',
        'X_mm': '', 'Y_mm': '', 'Z_mm': '', 'Dist_camera_mm': '',
        'Tilt_deg': '', 'Tilt_X_deg': '', 'Tilt_Y_deg': '',
    }
    for i, d in enumerate(dists_m):
        line_row[f'Dist_{i+1}_{i+2}_mm'] = f"{d * 1000:.2f}"
    for i in range(len(dists_m), 4):
        line_row[f'Dist_{i+1}_{i+2}_mm'] = ''
    line_row['Line_fit_RMS_mm'] = f"{line_rms_m * 1000:.2f}"
    line_row['Line_fit_max_mm'] = f"{line_max_m * 1000:.2f}"
    results_data.append(line_row)

    print(f"\u2705 Kalman filter applied to {sum(len(m) for m in raw_measurements)} raw measurements")
    print(f"\u2705 Output: {len(filtered_valves)} valves (left-to-right sorted)")
    
    # Display results table
    print("\n" + "="*80)
    print("RESULTS TABLE")
    print("="*80)
    
    if len(results_data) == 0:
        print("\u26a0\ufe0f  No results to display")
        return 1
    
    # Create DataFrame
    df = pd.DataFrame(results_data)
    
    # Display table
    print("\n" + df.to_string(index=False))
    
    # Save to CSV
    csv_path = run_dir / f"results_{run_timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n\u2705 Results saved to: {csv_path}")

    # Append this run to collated CSV (one row per run: X_mm, Y_mm, Z_mm, Tilts, Dist_camera_mm + run metadata)
    collated_path = base_dir / "collated_results.csv"
    valve_rows = [r for r in results_data if r.get("Valve", "").startswith("V")]
    collated_row = {
        "run_timestamp": run_timestamp,
        "run_dir": run_dir.name,
        "valve_number": valve_number,
        "camera_height_mm": camera_height_mm,
        "camera_distance_mm": camera_distance_mm,
        "num_frames": num_captures,
    }
    for i, r in enumerate(valve_rows, 1):
        collated_row[f"V{i}_X_mm"] = r.get("X_mm", "")
        collated_row[f"V{i}_Y_mm"] = r.get("Y_mm", "")
        collated_row[f"V{i}_Z_mm"] = r.get("Z_mm", "")
        collated_row[f"V{i}_Tilt_deg"] = r.get("Tilt_deg", "")
        collated_row[f"V{i}_Tilt_X_deg"] = r.get("Tilt_X_deg", "")
        collated_row[f"V{i}_Tilt_Y_deg"] = r.get("Tilt_Y_deg", "")
        collated_row[f"V{i}_Dist_camera_mm"] = r.get("Dist_camera_mm", "")
    write_header = not collated_path.exists()
    collated_df = pd.DataFrame([collated_row])
    collated_df.to_csv(collated_path, mode="a", index=False, header=write_header)
    print(f"\u2705 Collated results appended to: {collated_path}")
    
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
    timeout = 30  # seconds
    
    while True:
        key = cv2.waitKey(100) & 0xFF  # Check every 100ms
        
        if key != 255:  # Key pressed
            break
        
        if key == ord('q') or key == 27:  # 'q' or ESC
            break
        
        # Check timeout
        if time.time() - start_time > timeout:
            print(f"\n  \u23f1\ufe0f  Timeout ({timeout}s) - closing preview window")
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
    print(f"\u2705 Preview image saved to: {preview_path}")
    
    # Summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    n_valves = len(filtered_valves)
    print(f"Frames captured: {num_captures}")
    print(f"Total valves detected: {n_valves}")
    if n_valves > 0:
        z_values = [float(r['Z_mm']) for r in results_data if r['Valve'].startswith('V')]
        tilt_values = [float(r['Tilt_deg']) for r in results_data if r['Valve'].startswith('V')]
        print(f"Average depth (Z): {np.mean(z_values):.2f} mm")
        print(f"Average tilt: {np.mean(tilt_values):.2f}deg")
    if len(dists_m) > 0:
        print(f"Consecutive valve distances (mm): " + ", ".join(f"{d * 1000:.2f}" for d in dists_m))
        print(f"Line fit RMS error: {line_rms_m*1000:.2f} mm")
        print(f"Line fit max deviation: {line_max_m*1000:.2f} mm")
    print("="*80)
    print(f"\n\u2705 All outputs saved to: {run_dir}")
    print(f"   - captures/ : RGB and depth images")
    print(f"   - results_{run_timestamp}.csv, preview.jpg, log.txt")
    print("="*80)

    if getattr(args, "s3_bucket", None):
        print("\n[S3] Uploading results...")
        upload_run_to_s3(
            args.s3_bucket,
            args.s3_prefix or "gemini-runs-2",
            csv_path,
            preview_path,
            collated_path,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())


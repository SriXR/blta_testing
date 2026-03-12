#!/usr/bin/env python3
"""
Gemini Local Testing (New)
Built on depth_visual's precision depth pipeline with multi-frame Kalman filtering.

Per-capture depth pipeline (from depth_visual):
  - Collect N depth frames -> per-pixel median + MAD outlier rejection (float32 mm)
  - Lens undistortion for RGB and depth
  - AdvancedEllipseDetector for subpixel center
  - Subpixel depth sampling (closest-valid-pixel + bilinear fallback)

Multi-frame capture + Kalman (from gemini_local_testing):
  - Capture M frames (--frames), each with DEPTH_FRAMES depth frames for temporal median
  - 3-point tilt calculation (sample at 100 px radius, 0/120/240 degrees)
  - Kalman filter for smooth state estimation
  - Results table, CSV, preview image, log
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
import sys
from typing import List, Tuple, Optional
import pandas as pd
#from pyorbbecsdk import OBPropertyID

sys.path.insert(0, str(Path(__file__).parent))
from advanced_ellipse_detector import AdvancedEllipseDetector, EllipseParams
from valve_kalman_filter import ValveKalmanFilter, kalman_filter_valve_results

try:
    from pyorbbecsdk import OBError
except ImportError:
    OBError = Exception

try:
    from pyorbbecsdk import OBSensorType, OBAlignMode, OBFormat, OBPropertyID
    HAS_OB = True
except ImportError:
    HAS_OB = False
    OBSensorType = None
    OBAlignMode = None
    OBFormat = None
    OBPropertyID = None

try:
    import boto3
    HAS_BOTO3 = True
except ImportError:
    HAS_BOTO3 = False

# \u2500\u2500 Constants \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

NUM_VALVES = 5
ROI_PADDING_PX = 35
DEPTH_FRAMES = 15           # depth frames per capture for temporal median
TILT_RADIUS_PX = 100        # radius for 3-point tilt sampling (pixels)
TILT_ANGLES_DEG = [0, 120, 240]  # sample angles (degrees)
GEMINI_BASELINE_MM = 60.0       # stereo baseline (mm) for Gemini 335L


# \u2500\u2500 Extrinsic calibration (camera -> back-plate/world) \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
# These define the rigid transform from camera frame to your mechanical / back-plate frame.
# By default this is identity (no change). After you do an extrinsic calibration using
# known points on the back plate, fill EXTRINSIC_ROT (3x3) and EXTRINSIC_TRANS (3,)
# so that X/Y/Z_mm in the CSV match your drawing coordinates.

EXTRINSIC_ROT = np.eye(3, dtype=np.float64)
EXTRINSIC_TRANS = np.zeros(3, dtype=np.float64)


CALIBRATION_DIR = Path("calibration")


def transform_to_backplate_frame(x: float, y: float, z: float) -> Tuple[float, float, float]:
    """
    Map camera-frame 3D point (X, Y, Z in metres) into the mechanical/back-plate frame.
    Uses EXTRINSIC_ROT and EXTRINSIC_TRANS (updated by alignment calibration if available).
    """
    cam = np.array([x, y, z], dtype=np.float64)
    world = EXTRINSIC_ROT @ cam + EXTRINSIC_TRANS
    return float(world[0]), float(world[1]), float(world[2])


def compute_alignment_rotation(centers_3d_m):
    """
    Given >= 2 valve centres (in metres, camera frame), compute a rotation matrix R
    that aligns the valve line with the X-axis so that all Y values become ~equal.

    Returns (R, centroid) where:
        R      : 3x3 rotation matrix
        centroid: 3-vector, mean of the valve centres
    """
    pts = np.array(centers_3d_m, dtype=np.float64)
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid
    _, _, Vt = np.linalg.svd(centered)

    line_dir = Vt[0]
    if line_dir[0] < 0:
        line_dir = -line_dir
    x_axis = line_dir / np.linalg.norm(line_dir)

    z_approx = np.array([0.0, 0.0, 1.0])
    y_axis = np.cross(z_approx, x_axis)
    yn = np.linalg.norm(y_axis)
    if yn < 1e-8:
        y_axis = np.array([0.0, 1.0, 0.0])
    else:
        y_axis = y_axis / yn
    z_axis = np.cross(x_axis, y_axis)
    z_axis = z_axis / np.linalg.norm(z_axis)

    R = np.vstack([x_axis, y_axis, z_axis])
    return R, centroid


def save_alignment_calibration(R, centroid, centers_3d_m, calib_dir=None):
    """Save alignment calibration to disk."""
    if calib_dir is None:
        calib_dir = CALIBRATION_DIR
    calib_dir = Path(calib_dir)
    calib_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(calib_dir / "alignment_R.npy"), R)
    np.save(str(calib_dir / "alignment_centroid.npy"), centroid)
    np.save(str(calib_dir / "alignment_centers_3d.npy"), np.array(centers_3d_m))
    print(f"  Alignment calibration saved to: {calib_dir}/")


def load_alignment_calibration(calib_dir=None):
    """
    Load alignment calibration from disk.
    Returns (R, centroid) or (None, None) if not found.
    """
    if calib_dir is None:
        calib_dir = CALIBRATION_DIR
    calib_dir = Path(calib_dir)
    r_path = calib_dir / "alignment_R.npy"
    c_path = calib_dir / "alignment_centroid.npy"
    if r_path.exists() and c_path.exists():
        R = np.load(str(r_path))
        centroid = np.load(str(c_path))
        if R.shape == (3, 3) and centroid.shape == (3,):
            return R, centroid
    return None, None


# \u2500\u2500 Camera helpers \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

def _print_uvc_hint():
    print("\nUVC open failed (e.g. -6) usually means:")
    print("  - Another app has the camera open (close Orbbec Viewer, etc.).")
    print("  - Permission denied: add udev rules or run with sudo.")
    print("  - Try unplugging and replugging the USB cable.")


def get_sensor_type(pipeline, sensor_name):
    try:
        return getattr(pipeline, sensor_name)
    except AttributeError:
        if HAS_OB:
            sensor_map = {
                'OB_SENSOR_COLOR': 'COLOR_SENSOR',
                'OB_SENSOR_DEPTH': 'DEPTH_SENSOR',
            }
            mapped = sensor_map.get(sensor_name, sensor_name)
            try:
                return getattr(OBSensorType, mapped)
            except AttributeError:
                pass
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
    expected = width * height * 3
    try:
        if HAS_OB:
            if color_format == OBFormat.RGB:
                if data.size != expected:
                    return None
                return cv2.cvtColor(data.reshape((height, width, 3)), cv2.COLOR_RGB2BGR)
            elif color_format == OBFormat.BGR:
                if data.size != expected:
                    return None
                return data.reshape((height, width, 3)).copy()
            elif color_format == OBFormat.MJPG:
                return cv2.imdecode(data, cv2.IMREAD_COLOR)
            else:
                if data.size == expected:
                    return cv2.cvtColor(data.reshape((height, width, 3)), cv2.COLOR_RGB2BGR)
                elif data.size < expected * 0.5:
                    return cv2.imdecode(data, cv2.IMREAD_COLOR)
                return None
        else:
            if data.size == expected:
                return cv2.cvtColor(data.reshape((height, width, 3)), cv2.COLOR_RGB2BGR)
            elif data.size < expected * 0.5:
                return cv2.imdecode(data, cv2.IMREAD_COLOR)
            return None
    except Exception:
        return None


def process_depth_frame(depth_frame, depth_scale):
    """Return depth in mm as float32."""
    if depth_frame is None:
        return None
    try:
        width = depth_frame.get_width()
        height = depth_frame.get_height()
        raw = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
        depth_mm = raw.reshape((height, width)).astype(np.float32) * depth_scale * 1000.0
        depth_mm[(depth_mm < 20.0) | (depth_mm > 10000.0)] = 0.0
    except Exception:
        return None
    return depth_mm


def get_camera_intrinsics_and_distortion(pipeline):
    """Return (camera_matrix K, dist_coeffs D) from device, or (None, None)."""
    try:
        cp = pipeline.get_camera_param()
        intr = cp.rgb_intrinsic
        fx, fy, cx, cy = intr.fx, intr.fy, intr.cx, intr.cy
        if fx <= 0:
            return None, None
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        dist = cp.rgb_distortion
        D = np.array([dist.k1, dist.k2, dist.p1, dist.p2, dist.k3], dtype=np.float64)
        return K, D
    except Exception:
        return None, None


def get_ir_fx(pipeline):
    """Return IR/depth sensor fx from device, or None."""
    try:
        cp = pipeline.get_camera_param()
        ir_fx = cp.depth_intrinsic.fx
        return float(ir_fx) if ir_fx > 0 else None
    except Exception:
        return None


def get_baseline_mm(pipeline):
    """Return stereo baseline in mm from device, or fall back to constant."""
    try:
        cp = pipeline.get_camera_param()
        if hasattr(cp, 'baseline') and cp.baseline > 0:
            return float(cp.baseline)
        t = cp.transform
        if hasattr(t, 'trans'):
            tx = t.trans[0] if hasattr(t.trans, '__getitem__') else t.trans
            if abs(tx) > 1.0:
                return abs(float(tx))
    except Exception:
        pass
    return GEMINI_BASELINE_MM


# \u2500\u2500 Depth sampling \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

def bilinear_depth(depth_map, x, y):
    """Bilinear interpolation of depth at sub-pixel (x, y). Skips zero (invalid) pixels."""
    h, w = depth_map.shape
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1, y1 = x0 + 1, y0 + 1
    if x0 < 0 or y0 < 0 or x1 >= w or y1 >= h:
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < w and 0 <= iy < h:
            return float(depth_map[iy, ix])
        return 0.0
    fx_w = x - x0
    fy_w = y - y0
    vals = np.array([
        depth_map[y0, x0], depth_map[y0, x1],
        depth_map[y1, x0], depth_map[y1, x1],
    ], dtype=np.float32)
    weights = np.array([
        (1 - fx_w) * (1 - fy_w), fx_w * (1 - fy_w),
        (1 - fx_w) * fy_w,       fx_w * fy_w,
    ], dtype=np.float32)
    valid = vals > 0
    if not np.any(valid):
        return 0.0
    return float(np.sum(vals[valid] * weights[valid]) / np.sum(weights[valid]))


def depth_at_closest_valid_pixel(depth_map, cx, cy, half=4):
    """
    In a (2*half+1)x(2*half+1) grid around (cx, cy), find the valid pixel
    closest to the subpixel center and return its depth.
    """
    h, w = depth_map.shape
    center_ix = int(round(cx))
    center_iy = int(round(cy))
    best_d2 = float('inf')
    best_depth = 0.0
    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            iy = center_iy + dy
            ix = center_ix + dx
            if 0 <= iy < h and 0 <= ix < w:
                d_val = depth_map[iy, ix]
                if d_val > 0:
                    dist_sq = (ix + 0.5 - cx) ** 2 + (iy + 0.5 - cy) ** 2
                    if dist_sq < best_d2:
                        best_d2 = dist_sq
                        best_depth = float(d_val)
    return best_depth


def disparity_plane_depth(depth_map, cx, cy, ir_fx, baseline_mm, half=4):
    """
    Fit a plane in disparity space over a (2*half+1)x(2*half+1) grid around
    (cx, cy), evaluate at the subpixel center, and convert back to depth (mm).

    disparity = (ir_fx * baseline_mm) / depth_mm
    Plane model: disp = a*px + b*py + c  (least-squares fit)
    Returns depth_mm at center, or 0.0 on failure.
    """
    h, w = depth_map.shape
    cix = int(round(cx))
    ciy = int(round(cy))
    xs, ys, disps = [], [], []
    fb = ir_fx * baseline_mm
    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            iy = ciy + dy
            ix = cix + dx
            if 0 <= iy < h and 0 <= ix < w:
                d = float(depth_map[iy, ix])
                if d > 0:
                    xs.append(float(ix))
                    ys.append(float(iy))
                    disps.append(fb / d)
    if len(xs) < 3:
        return 0.0
    A = np.column_stack([xs, ys, np.ones(len(xs))])
    b_vec = np.array(disps, dtype=np.float64)
    try:
        result, _, _, _ = np.linalg.lstsq(A, b_vec, rcond=None)
    except np.linalg.LinAlgError:
        return 0.0
    center_disp = result[0] * cx + result[1] * cy + result[2]
    if center_disp <= 0:
        return 0.0
    return float(fb / center_disp)


# \u2500\u2500 3D position \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

def calculate_3d_position(cx_img, cy_img, depth_map, fx, fy, cx_intr, cy_intr,
                          ir_fx=None, baseline_mm=None):
    """
    3D from subpixel center.  depth_map is float32 mm.  Returns (X, Y, Z) in metres.
    If ir_fx and baseline_mm are provided, uses disparity plane fitting (9x9 grid)
    as primary method with closest-valid-pixel / bilinear fallback.
    """
    d_mm = 0.0
    if ir_fx is not None and baseline_mm is not None and ir_fx > 0 and baseline_mm > 0:
        d_mm = disparity_plane_depth(depth_map, cx_img, cy_img, ir_fx, baseline_mm, half=4)
    if d_mm <= 0:
        d_mm = depth_at_closest_valid_pixel(depth_map, cx_img, cy_img, half=4)
    if d_mm <= 0:
        d_mm = bilinear_depth(depth_map, cx_img, cy_img)
    if d_mm <= 0:
        return None
    Z = d_mm / 1000.0
    X = (cx_img - cx_intr) * Z / fx
    Y = (cy_img - cy_intr) * Z / fy
    return (X, Y, Z)


# \u2500\u2500 3-point tilt \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

def calculate_tilt_3point(depth_map, cx_img, cy_img, fx, fy, cx_intr, cy_intr,
                          radius_px=TILT_RADIUS_PX, angles_deg=None):
    """
    Compute surface normal by sampling depth at 3 points (0, 120, 240 deg)
    on a circle of *radius_px* around the valve centre, converting each to
    3-D, then taking the cross-product.
    Returns (tilt_deg, tilt_x_deg, tilt_y_deg).
    """
    if angles_deg is None:
        angles_deg = TILT_ANGLES_DEG

    h, w = depth_map.shape
    points_3d = []
    for angle_deg in angles_deg:
        angle_rad = np.radians(angle_deg)
        px = cx_img + radius_px * np.cos(angle_rad)
        py = cy_img + radius_px * np.sin(angle_rad)
        if not (0 <= px < w and 0 <= py < h):
            continue
        d_mm = depth_at_closest_valid_pixel(depth_map, px, py, half=4)
        if d_mm <= 0:
            d_mm = bilinear_depth(depth_map, px, py)
        if d_mm <= 0:
            continue
        Z = d_mm / 1000.0
        X = (px - cx_intr) * Z / fx
        Y = (py - cy_intr) * Z / fy
        points_3d.append(np.array([X, Y, Z]))

    if len(points_3d) < 3:
        return 0.0, 0.0, 0.0

    v1 = points_3d[1] - points_3d[0]
    v2 = points_3d[2] - points_3d[0]
    normal = np.cross(v1, v2)
    norm_len = np.linalg.norm(normal)
    if norm_len < 1e-8:
        return 0.0, 0.0, 0.0
    normal = normal / norm_len

    if normal[2] < 0:
        normal = -normal

    tilt_deg = np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0)))
    tilt_x_deg = np.degrees(np.arctan2(normal[0], normal[2]))
    tilt_y_deg = np.degrees(np.arctan2(normal[1], normal[2]))
    return tilt_deg, tilt_x_deg, tilt_y_deg


# \u2500\u2500 Kalman / line helpers \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

def tilt_to_normal(tilt_deg: float, tilt_x_deg: float, tilt_y_deg: float) -> np.ndarray:
    tilt_rad = np.deg2rad(tilt_deg)
    tilt_x_rad = np.deg2rad(tilt_x_deg)
    tilt_y_rad = np.deg2rad(tilt_y_deg)
    nz = np.cos(tilt_rad)
    nx = nz * np.tan(tilt_x_rad) if abs(np.cos(tilt_x_rad)) > 1e-8 else 0.0
    ny = nz * np.tan(tilt_y_rad) if abs(np.cos(tilt_y_rad)) > 1e-8 else 0.0
    n = np.array([nx, ny, nz], dtype=np.float64)
    norm = np.linalg.norm(n)
    return n / norm if norm > 1e-8 else np.array([0.0, 0.0, 1.0])


def build_kalman_measurement(valve_id, position_3d, tilt_deg, tilt_x_deg, tilt_y_deg,
                             ellipse_center_roi, ellipse_axes, ellipse_angle, bbox, conf):
    normal = tilt_to_normal(tilt_deg, tilt_x_deg, tilt_y_deg)
    return {
        "valve_id": valve_id,
        "center_3d": {"x": position_3d[0], "y": position_3d[1], "z": position_3d[2]},
        "tilt": {"total_deg": tilt_deg, "x_deg": tilt_x_deg, "y_deg": tilt_y_deg},
        "normal": {"x": float(normal[0]), "y": float(normal[1]), "z": float(normal[2])},
        "ellipse": {
            "center": [float(ellipse_center_roi[0]), float(ellipse_center_roi[1])],
            "axes": [float(ellipse_axes[0]), float(ellipse_axes[1])],
            "angle": float(ellipse_angle),
            "confidence": float(conf),
        },
        "bbox": {"x1": float(bbox[0]), "y1": float(bbox[1]),
                 "x2": float(bbox[2]), "y2": float(bbox[3])},
    }


def compute_line_metrics(centers_3d: List[Tuple[float, float, float]]):
    n = len(centers_3d)
    if n < 2:
        return [], 0.0, 0.0
    distances_m = []
    for i in range(n - 1):
        d = float(np.linalg.norm(np.array(centers_3d[i + 1]) - np.array(centers_3d[i])))
        distances_m.append(d)
    pts = np.array(centers_3d, dtype=float)
    centroid = np.mean(pts, axis=0)
    centered = pts - centroid
    _, _, Vt = np.linalg.svd(centered)
    direction = Vt[0]
    residuals = [float(np.linalg.norm(p - (centroid + np.dot(p - centroid, direction) * direction)))
                 for p in pts]
    rms_m = float(np.sqrt(np.mean(np.array(residuals) ** 2)))
    max_m = float(max(residuals))
    return distances_m, rms_m, max_m


# \u2500\u2500 Box helpers \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

def _box_inside(a, b, tol=2):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    if (ax1, ay1, ax2, ay2) == (bx1, by1, bx2, by2):
        return False
    return bx1 <= ax1 + tol and by1 <= ay1 + tol and ax2 <= bx2 + tol and ay2 <= by2 + tol


def _box_iou(a, b):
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


def filter_nested_boxes_and_select(boxes_list):
    if not boxes_list:
        return []
    outer = []
    for i, item in enumerate(boxes_list):
        box_a = item[:4]
        is_inner = any(_box_inside(box_a, other[:4]) for j, other in enumerate(boxes_list) if i != j)
        if not is_inner:
            outer.append(item)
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
    deduped.sort(key=lambda item: (item[0] + item[2]) / 2)
    return deduped[:NUM_VALVES]


# \u2500\u2500 Utility \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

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


def upload_run_to_s3(bucket, prefix, csv_path, preview_path, collated_path):
    if not HAS_BOTO3:
        print("  S3 upload skipped: boto3 not installed")
        return False
    try:
        s3 = boto3.client("s3")
        prefix = prefix.rstrip("/")
        run_name = csv_path.parent.name
        for p in (csv_path, preview_path, collated_path):
            if p.exists():
                key = f"{prefix}/{run_name}/{p.name}" if p != collated_path else f"{prefix}/collated_results.csv"
                s3.upload_file(str(p), bucket, key)
        print(f"  Uploaded to s3://{bucket}/{prefix}/")
        return True
    except Exception as e:
        print(f"  S3 upload failed: {e}")
        return False


def signal_handler(sig, frame):
    print("\n\n  Interrupted (Ctrl+C).  Cleaning up...")
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    sys.exit(1)


# \u2500\u2500 Per-pixel median depth from N frames \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

def collect_median_depth(pipeline, depth_scale, n_frames, preview_window_name=None):
    """
    Collect *n_frames* depth frames from a running pipeline, compute per-pixel
    robust median (MAD outlier rejection).  Returns (depth_float32_mm, rgb_latest, n_collected).
    While collecting, optionally update *preview_window_name* with the latest RGB.
    Returns the last valid RGB captured during collection so caller has a
    frame close in time to the depth data.
    """
    depth_stack: List[np.ndarray] = []
    last_rgb = None
    max_attempts = n_frames * 5 + 50
    attempts = 0

    while attempts < max_attempts and len(depth_stack) < n_frames:
        frameset = pipeline.wait_for_frames(100)
        attempts += 1
        if frameset is None:
            continue

        cf = frameset.get_color_frame()
        if cf is not None:
            rgb = process_color_frame(cf)
            if rgb is not None:
                last_rgb = rgb
                if preview_window_name:
                    preview = cv2.resize(rgb, (640, int(rgb.shape[0] * 640 / rgb.shape[1])))
                    cv2.imshow(preview_window_name, preview)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        return None, None, 0

        df = frameset.get_depth_frame()
        if df is not None:
            d = process_depth_frame(df, depth_scale)
            if d is not None:
                depth_stack.append(d)

    if not depth_stack:
        return None, last_rgb, 0

    stack = np.stack(depth_stack, axis=0)
    stack[stack == 0] = np.nan
    with np.errstate(all='ignore'):
        pixel_median = np.nanmedian(stack, axis=0)
        pixel_mad = np.nanmedian(np.abs(stack - pixel_median[np.newaxis, :, :]), axis=0)
        threshold = np.maximum(3.0 * pixel_mad / 0.6745, 5.0)
        deviation = np.abs(stack - pixel_median[np.newaxis, :, :])
        stack[deviation > threshold[np.newaxis, :, :]] = np.nan
        depth = np.nanmedian(stack, axis=0).astype(np.float32)
    depth = np.nan_to_num(depth, nan=0.0)

    return depth, last_rgb, len(depth_stack)


# \u2500\u2500 Main \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

def main():
    parser = argparse.ArgumentParser(
        description="Gemini Local Testing (New) - precision depth + multi-frame Kalman")
    parser.add_argument("--frames", "-f", type=int, default=30,
                        help="Number of captures (default: 30)")
    parser.add_argument("--depth-frames", type=int, default=DEPTH_FRAMES,
                        help=f"Depth frames per capture for temporal median (default: {DEPTH_FRAMES})")
    parser.add_argument("--tilt-radius", type=int, default=TILT_RADIUS_PX,
                        help=f"Tilt sampling radius in pixels (default: {TILT_RADIUS_PX})")
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="YOLO model path (e.g. yolo26n.pt, yolo26n-seg.pt, or models/best1.pt)")
    parser.add_argument("--s3-bucket", type=str, default=None,
                        help="S3 bucket for upload")
    parser.add_argument("--s3-prefix", type=str, default="gemini-runs-new",
                        help="S3 key prefix")
    args = parser.parse_args()

    num_captures = max(1, min(args.frames, 200))
    depth_per_capture = max(3, min(args.depth_frames, 60))
    tilt_radius = max(10, args.tilt_radius)

    # \u2500\u2500 Run configuration \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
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

    signal.signal(signal.SIGINT, signal_handler)

    # \u2500\u2500 Run directory \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    base_dir = Path("test_7")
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

    print("=" * 80)
    print(f"GEMINI LOCAL TESTING (NEW) - {num_captures} Frames with Kalman Filter")
    print("=" * 80)
    print(f"Depth: per-pixel median of {depth_per_capture} frames + MAD outlier rejection (float32 mm)")
    print(f"Tilt: 3-point sampling at {tilt_radius} px radius (0/120/240 deg)")
    print(f"Run dir: {run_dir}")
    print(f"Log: {log_path}")
    print(f"Config: valve_number={valve_number}, camera_height={camera_height_mm} mm, "
          f"camera_distance={camera_distance_mm} mm")

    # \u2500\u2500 Camera initialisation \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    print("\n[1] Initializing Gemini camera...")
    try:
        context = Context()
        devices = context.query_devices()
    except RuntimeError as e:
        print(f"Camera context/query failed: {e}")
        _print_uvc_hint()
        return 1

    if not devices:
        print("No Gemini camera found")
        return 1

    try:
        device = devices[0]
        pipeline = Pipeline(device)
    except RuntimeError as e:
        print(f"Camera open failed: {e}")
        _print_uvc_hint()
        return 1

    config = Config()

    # High Accuracy depth work mode
    try:
        mode_list = device.get_depth_work_mode_list()
        for i in range(mode_list.get_count()):
            m = mode_list.get_depth_work_mode_by_index(i)
            name = m.name if hasattr(m, 'name') else str(m)
            if "high" in name.lower() and "accuracy" in name.lower():
                device.set_depth_work_mode(name)
                print(f"  Depth work mode set to: {name}")
                break
    except Exception:
        pass

    target_w, target_h = 1280, 800

    # Color profile
    sensor_color = get_sensor_type(pipeline, 'OB_SENSOR_COLOR')
    profile_list = pipeline.get_stream_profile_list(sensor_color)
    color_profile = None
    if HAS_OB and hasattr(OBFormat, 'RGB'):
        try:
            color_profile = profile_list.get_video_stream_profile(target_w, target_h, OBFormat.RGB, 30)
        except Exception:
            pass
    if color_profile is None:
        color_profile = get_default_profile(profile_list)
        print(f"  Color: default (1280x800 not available)")
    else:
        print(f"  Color: {target_w}x{target_h}")
    config.enable_stream(color_profile)

    # Depth profile
    sensor_depth = get_sensor_type(pipeline, 'OB_SENSOR_DEPTH')
    depth_profile_list = pipeline.get_stream_profile_list(sensor_depth)
    depth_profile = None
    depth_fmt = getattr(OBFormat, 'Y16', None) if HAS_OB else None
    if depth_fmt is not None:
        try:
            depth_profile = depth_profile_list.get_video_stream_profile(target_w, target_h, depth_fmt, 30)
        except Exception:
            pass
    if depth_profile is None:
        depth_profile = get_default_profile(depth_profile_list)
        print(f"  Depth: default (1280x800 not available)")
    else:
        print(f"  Depth: {target_w}x{target_h}")
    config.enable_stream(depth_profile)

    try:
        dw = depth_profile.get_width()
        dh = depth_profile.get_height()
        dfps = depth_profile.get_fps()
        print(f"  Depth stream: {dw}x{dh} @ {dfps}fps")
    except Exception:
        pass

    # D2C software alignment
    if HAS_OB and OBAlignMode is not None:
        config.set_align_mode(OBAlignMode.SW_MODE)
        print("  Alignment: D2C (software)")
    else:
        print("  Alignment: not available")

    try:
        pipeline.start(config)
    except (RuntimeError, OBError) as e:
        err_str = str(e).lower()
        if "d2c" in err_str or "not support" in err_str:
            print("  Alignment not supported; retrying without alignment.")
            config = Config()
            config.enable_stream(color_profile)
            config.enable_stream(depth_profile)
            try:
                pipeline.start(config)
            except (RuntimeError, OBError) as e2:
                print(f"Pipeline start failed: {e2}")
                _print_uvc_hint()
                return 1
        else:
            print(f"Pipeline start failed: {e}")
            _print_uvc_hint()
            return 1
    try:
        device.set_bool_property(OBPropertyID.OB_PROP_LASER_BOOL, True)
        laser_value = 3
        device.set_int_property(OBPropertyID.OB_PROP_LASER_CONTROL_INT, laser_value)
        print(f"  Laser control level set to: {laser_value}")
        energy_prop = getattr(OBPropertyID, 'OB_PROP_LASER_ENERGY_LEVEL_INT', None)
        if energy_prop is not None:
            device.set_int_property(energy_prop, laser_value)
            print(f"  Laser energy level set to: {laser_value}")
    except Exception as e:
        print(f"Laser control failed: {e}")

    # Depth scale
    try:
        depth_scale = device.get_depth_scale()
        if depth_scale is None or depth_scale == 0:
            depth_scale = 0.001
    except Exception:
        depth_scale = 0.001
    print(f"  Depth scale: {depth_scale}")

    # \u2500\u2500 Camera parameters printout \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    info = device.get_device_info()
    print(f"\n--- Camera ---")
    print(f"  Device: {info.get_name()} (S/N: {info.get_serial_number()})")

    print("\n--- Depth Work Mode ---")
    try:
        print(f"  Current: {device.get_depth_work_mode()}")
    except Exception as e:
        print(f"  Current: error ({e})")

    print("\n--- Laser Control ---")
    if HAS_OB and OBPropertyID is not None:
        for prop_name, label in [
            ("OB_PROP_LASER_BOOL", "Laser enabled"),
            ("OB_PROP_LASER_CONTROL_INT", "Laser level"),
            ("OB_PROP_LASER_ENERGY_LEVEL_INT", "Laser energy level"),
            ("OB_PROP_LDP_BOOL", "LDP (safety)"),
        ]:
            prop = getattr(OBPropertyID, prop_name, None)
            if prop is None:
                continue
            try:
                val = device.get_bool_property(prop) if "BOOL" in prop_name else device.get_int_property(prop)
                print(f"  {label}: {val}")
            except Exception:
                pass

    # \u2500\u2500 Intrinsics + undistortion maps \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    K, D = get_camera_intrinsics_and_distortion(pipeline)
    undistort_map1 = undistort_map2 = None
    new_K = None
    if K is not None:
        fx, fy = K[0, 0], K[1, 1]
        cx_intr, cy_intr = K[0, 2], K[1, 2]
        print(f"\n  Intrinsics: fx={fx:.2f} fy={fy:.2f} cx={cx_intr:.2f} cy={cy_intr:.2f}")
        print(f"  Distortion: {D}")
    else:
        fx, fy = 611.71, 611.74
        cx_intr, cy_intr = 639.72, 360.88
        print(f"\n  Intrinsics: defaults fx={fx} fy={fy} cx={cx_intr} cy={cy_intr}")

    ir_fx = get_ir_fx(pipeline)
    baseline_mm = get_baseline_mm(pipeline)
    print(f"  IR fx: {ir_fx}  Baseline: {baseline_mm:.1f} mm")

    # Load alignment calibration if available
    global EXTRINSIC_ROT, EXTRINSIC_TRANS
    calib_R, calib_centroid = load_alignment_calibration()
    has_alignment_calib = calib_R is not None
    if has_alignment_calib:
        EXTRINSIC_ROT = calib_R
        print(f"\n  Alignment calibration loaded from {CALIBRATION_DIR}/")
        print(f"  Rotation matrix:\n{calib_R}")
    else:
        print(f"\n  No alignment calibration found in {CALIBRATION_DIR}/")
        print("  Will compute from this run's valve centres and save for future runs.")

    # Warm-up
    print("\n[2] Warming up camera (15 frames)...")
    for _ in range(15):
        pipeline.wait_for_frames(100)

    # Compute undistortion maps after warm-up (need a frame to know resolution)
    undistort_computed = False

    # \u2500\u2500 Load models \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    print("\n[3] Loading YOLO model...")
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir if (script_dir / "models").exists() else script_dir.parent

    if args.model:
        model_path = Path(args.model)
        if not model_path.exists():
            print(f"YOLO model not found: {model_path}")
            pipeline.stop()
            return 1
        model_str = str(model_path)
    else:
        best_local = project_root / "models" / "best1.pt"
        if best_local.exists():
            model_str = str(best_local)
        else:
            model_str = "yolo26n-seg.pt"

    from ultralytics import YOLO
    yolo_model = YOLO(model_str)
    print(f"  Model: {model_str}")

    print("[4] Initializing Advanced Ellipse Detector...")
    ellipse_detector = AdvancedEllipseDetector()

    # \u2500\u2500 Capture loop \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    raw_measurements: List[List[dict]] = []
    last_rgb = None
    last_intrinsics = (fx, fy, cx_intr, cy_intr)
    preview_name = "Preview - Capturing"

    print("\n" + "=" * 80)
    print(f"CAPTURING {num_captures} IMAGES  ({depth_per_capture} depth frames each)")
    print("=" * 80)
    print("Press 'q' in preview to quit early")
    print("=" * 80)

    for capture_idx in range(1, num_captures + 1):
        t0 = time.time()

        # Collect depth stack + latest RGB
        depth, rgb, n_depth = collect_median_depth(
            pipeline, depth_scale, depth_per_capture, preview_name)

        if depth is None or rgb is None:
            if depth is None and rgb is None and n_depth == 0:
                print("\n  Quitting...")
                cv2.destroyAllWindows()
                pipeline.stop()
                return 1
            print(f"  Capture {capture_idx}: skipped (no {'depth' if depth is None else 'rgb'})")
            raw_measurements.append([])
            continue

        # Compute undistort maps on first valid frame
        if not undistort_computed and K is not None:
            h_img, w_img = rgb.shape[:2]
            new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w_img, h_img), 0)
            undistort_map1, undistort_map2 = cv2.initUndistortRectifyMap(
                K, D, None, new_K, (w_img, h_img), cv2.CV_32FC1)
            fx, fy = new_K[0, 0], new_K[1, 1]
            cx_intr, cy_intr = new_K[0, 2], new_K[1, 2]
            last_intrinsics = (fx, fy, cx_intr, cy_intr)
            undistort_computed = True
            print(f"  Undistort maps computed. New intrinsics: fx={fx:.2f} fy={fy:.2f} "
                  f"cx={cx_intr:.2f} cy={cy_intr:.2f}")

        # Undistort
        if undistort_map1 is not None:
            rgb = cv2.remap(rgb, undistort_map1, undistort_map2, cv2.INTER_LINEAR)
            depth = cv2.remap(depth, undistort_map1, undistort_map2, cv2.INTER_NEAREST)

        # Resize depth to match RGB if needed
        if depth.shape[:2] != rgb.shape[:2]:
            depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

        # Save raw captures
        capture_ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        rgb_path = captures_dir / f"capture_rgb_{capture_idx:02d}_{capture_ts}.jpg"
        depth_path = captures_dir / f"capture_depth_{capture_idx:02d}_{capture_ts}.npy"
        cv2.imwrite(str(rgb_path), rgb)
        np.save(str(depth_path), depth)

        elapsed = time.time() - t0
        n_valid = np.count_nonzero(depth)
        print(f"\n{'=' * 80}")
        print(f"CAPTURE {capture_idx}/{num_captures}  (depth: {n_depth} frames, "
              f"valid px: {100 * n_valid / depth.size:.1f}%,  {elapsed:.1f}s)")
        print(f"{'=' * 80}")
        print(f"  RGB: {rgb.shape}  Depth: {depth.shape}")
        print(f"  Saved: {rgb_path.name}, {depth_path.name}")

        # Show preview with capture info
        preview = cv2.resize(rgb, (640, int(rgb.shape[0] * 640 / rgb.shape[1])))
        msg = f"Capture {capture_idx}/{num_captures}"
        cv2.putText(preview, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(preview_name, preview)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n  Quitting...")
            cv2.destroyAllWindows()
            pipeline.stop()
            return 1

        last_rgb = rgb
        last_intrinsics = (fx, fy, cx_intr, cy_intr)

        # \u2500\u2500 YOLO detection \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        results = yolo_model(rgb, conf=0.50, iou=0.7, max_det=15, verbose=False)
        print("---- Raw YOLO detections ----")
        for box in results[0].boxes:
            print("Confidence:", float(box.conf[0]))
            print("------------------------------")
        raw_boxes = []

        if results[0].masks is not None:
            for i, box in enumerate(results[0].boxes):
                coords = box.xyxy[0].cpu().numpy()
                mask = results[0].masks.data[i].cpu().numpy()
                raw_boxes.append((coords[0], coords[1], coords[2], coords[3],
                                 float(box.conf[0]), mask))
        else:
            for box in results[0].boxes:
                coords = box.xyxy[0].cpu().numpy()
                raw_boxes.append((coords[0], coords[1], coords[2], coords[3],
                                 float(box.conf[0]), None))
        selected = filter_nested_boxes_and_select(raw_boxes)

        print(f"  YOLO: {len(raw_boxes)} raw -> {len(selected)} valve(s)")
        if not selected:
            print("  No valves; skipping frame")
            raw_measurements.append([])
            continue

        # \u2500\u2500 Per-valve processing \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        pad = ROI_PADDING_PX
        detections = []

        for box_tuple in selected:
            print("\n--- New YOLO detection ---")
            print("Box coords:", box_tuple[:4])
            fx1, fy1, fx2, fy2, conf, mask = box_tuple
            ix1 = max(0, int(np.floor(fx1)) - pad)
            iy1 = max(0, int(np.floor(fy1)) - pad)
            ix2 = min(rgb.shape[1], int(np.ceil(fx2)) + pad)
            iy2 = min(rgb.shape[0], int(np.ceil(fy2)) + pad)
            rgb_roi = rgb[iy1:iy2, ix1:ix2].copy()
            print("ROI bounds:", ix1, iy1, ix2, iy2)
            print("ROI shape:", rgb_roi.shape)
            print("Mask is None:", mask is None)
            if mask is not None:
                print("Mask sum:", np.sum(mask))
                mask_h, mask_w = mask.shape[:2]
                mx1 = max(0, min(mask_w, ix1))
                mx2 = max(0, min(mask_w, ix2))
                my1 = max(0, min(mask_h, iy1))
                my2 = max(0, min(mask_h, iy2))
                mask_roi = mask[my1:my2, mx1:mx2]
                if mask_roi.size == 0:
                    print("mask roi empty ->using bounding box only")
                else:
                    if mask_roi.shape[:2] != rgb_roi.shape[:2]:
                        mask_roi = cv2.resize(
                            mask_roi,
                            (rgb_roi.shape[1], rgb_roi.shape[0]),
                            interpolation=cv2.INTER_NEAREST
                        )
                    mask_roi = (mask_roi > 0.5).astype(np.uint8)
                    rgb_roi[mask_roi == 0] = 0
            if rgb_roi.size == 0:
                continue

            ellipse_result, _ = ellipse_detector.detect(rgb_roi)

            if ellipse_result is not None:
                print("Ellipse SUCCESS")
                ecx_roi, ecy_roi = ellipse_result.center
                ecx_full = ecx_roi + ix1
                ecy_full = ecy_roi + iy1
                e_axes = (ellipse_result.axes[0], ellipse_result.axes[1])
                e_angle = ellipse_result.angle
                e_conf = ellipse_result.confidence
            else:
                print("Ellipse Failed -> Fallback using yolo box center")
                ecx_full = (fx1 + fx2) / 2.0
                ecy_full = (fy1 + fy2) / 2.0
                ecx_roi = ecx_full - ix1
                ecy_roi = ecy_full - iy1
                e_axes = (fx2 - fx1, fy2 - fy1)
                e_angle = 0.0
                e_conf = 0.0

            print("Appending detection with center:", (ecx_full, ecy_full))
            detections.append({
                'box': (fx1, fy1, fx2, fy2),
                'conf': conf,
                'center': (ecx_full, ecy_full),
                'center_roi': (ecx_roi, ecy_roi),
                'ellipse_axes': e_axes,
                'ellipse_angle': e_angle,
                'ellipse_conf': e_conf,
            })

        detections.sort(key=lambda d: d['center'][0])

        frame_measurements = []
        for valve_id, det in enumerate(detections):
            ecx, ecy = det['center']
            position_3d = calculate_3d_position(ecx, ecy, depth, fx, fy, cx_intr, cy_intr,
                                                ir_fx=ir_fx, baseline_mm=baseline_mm)
            if position_3d is None or position_3d[2] <= 0:
                print("Rejected: invalid depth")
                continue
            tilt_deg, tilt_x_deg, tilt_y_deg = calculate_tilt_3point(
                depth, ecx, ecy, fx, fy, cx_intr, cy_intr, radius_px=tilt_radius)
            meas = build_kalman_measurement(
                valve_id, position_3d, tilt_deg, tilt_x_deg, tilt_y_deg,
                det['center_roi'], det['ellipse_axes'], det['ellipse_angle'],
                det['box'], det['conf'])
            frame_measurements.append(meas)
            d_mm_raw = depth_at_closest_valid_pixel(depth, ecx, ecy, half=4)
            d_mm_plane = disparity_plane_depth(depth, ecx, ecy, ir_fx or fx, baseline_mm or GEMINI_BASELINE_MM, half=4)
            print(f"  V{valve_id + 1}  conf={det['conf']:.2f}  "
                  f"center=({ecx:.1f},{ecy:.1f})  depth_raw={d_mm_raw:.1f}mm  depth_plane={d_mm_plane:.1f}mm  "
                  f"3D=({position_3d[0]*1000:.1f},{position_3d[1]*1000:.1f},{position_3d[2]*1000:.1f})mm  "
                  f"tilt={tilt_deg:.2f}deg")

        raw_measurements.append(frame_measurements)
        print(f"  Processed {len(frame_measurements)} valve(s)")

    cv2.destroyAllWindows()
    pipeline.stop()
    print("\nCamera stopped")

    # \u2500\u2500 Kalman filter \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    print("\n" + "=" * 80)
    print("APPLYING KALMAN FILTER")
    print("=" * 80)

    if not raw_measurements or all(len(m) == 0 for m in raw_measurements):
        print("  No measurements to filter")
        return 1

    filtered_valves = kalman_filter_valve_results(raw_measurements)
    if not filtered_valves:
        print("  No valves after Kalman filtering")
        return 1

    # Sort by X in camera frame for left-to-right ordering
    filtered_valves.sort(key=lambda v: v["center_3d"]["x"])

    centers_3d_cam = [(v["center_3d"]["x"], v["center_3d"]["y"], v["center_3d"]["z"])
                      for v in filtered_valves]

    # Compute and save alignment calibration if we don't have one yet
    if not has_alignment_calib and len(centers_3d_cam) >= 2:
        print("\n  Computing alignment calibration from valve centres...")
        calib_R, calib_centroid = compute_alignment_rotation(centers_3d_cam)
        EXTRINSIC_ROT = calib_R
        save_alignment_calibration(calib_R, calib_centroid, centers_3d_cam)
        print(f"  Rotation matrix:\n{calib_R}")

        # Show before/after Y spread
        ys_before = [c[1] * 1000 for c in centers_3d_cam]
        ys_after = [transform_to_backplate_frame(*c)[1] * 1000 for c in centers_3d_cam]
        print(f"  Y before alignment (mm): {[f'{y:.1f}' for y in ys_before]}")
        print(f"  Y after  alignment (mm): {[f'{y:.1f}' for y in ys_after]}")
        print(f"  Y spread: {max(ys_before)-min(ys_before):.1f} mm -> {max(ys_after)-min(ys_after):.1f} mm")

    # Use back-plate/world frame for line metrics (distances, RMS)
    centers_3d_world = [transform_to_backplate_frame(x, y, z) for (x, y, z) in centers_3d_cam]
    dists_m, line_rms_m, line_max_m = compute_line_metrics(centers_3d_world)

    total_meas = sum(len(m) for m in raw_measurements)
    print(f"  Kalman applied to {total_meas} raw measurements")
    print(f"  Output: {len(filtered_valves)} valves (left-to-right)")

    # \u2500\u2500 Results table \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    print("\n" + "=" * 80)
    print("RESULTS TABLE")
    print("=" * 80)

    if last_rgb is None:
        print("  No successful frame for visualization")
        return 1

    vis_image = last_rgb.copy()
    fx_vis, fy_vis, cx_vis, cy_vis = last_intrinsics
    results_data = []

    for sorted_idx, v in enumerate(filtered_valves, 1):
        c3d_cam = v["center_3d"]
        tlt = v["tilt"]
        bbox = v["bbox"]

        # Transform to back-plate/world frame for output coordinates
        wx, wy, wz = transform_to_backplate_frame(c3d_cam['x'], c3d_cam['y'], c3d_cam['z'])

        # Distance from camera (still in camera frame)
        dist_camera_mm = np.sqrt(c3d_cam['x']**2 + c3d_cam['y']**2 + c3d_cam['z']**2) * 1000.0

        results_data.append({
            'Valve': f"V{sorted_idx}",
            'X_mm': f"{wx * 1000:.2f}",
            'Y_mm': f"{wy * 1000:.2f}",
            'Z_mm': f"{wz * 1000:.2f}",
            'Dist_camera_mm': f"{dist_camera_mm:.2f}",
            'Tilt_deg': f"{tlt['total_deg']:.2f}",
            'Tilt_X_deg': f"{tlt['x_deg']:.2f}",
            'Tilt_Y_deg': f"{tlt['y_deg']:.2f}",
        })

        x1, y1 = int(bbox['x1']), int(bbox['y1'])
        x2, y2 = int(bbox['x2']), int(bbox['y2'])

        # Draw fitted ellipse using camera-frame geometry
        ellipse_center = (int(cx_vis + c3d_cam['x'] * fx_vis / c3d_cam['z']),
                          int(cy_vis + c3d_cam['y'] * fy_vis / c3d_cam['z']))
        axes = (int(v["ellipse"]["axes"][0] / 2), int(v["ellipse"]["axes"][1] / 2))
        angle = v["ellipse"]["angle"]
        if 0 <= ellipse_center[0] < vis_image.shape[1] and 0 <= ellipse_center[1] < vis_image.shape[0]:
            cv2.ellipse(vis_image, ellipse_center, axes, angle, 0, 360, (255, 0, 0), 2)

        Xc, Yc, Zc = c3d_cam['x'], c3d_cam['y'], c3d_cam['z']
        if Zc > 0.001:
            px = int(cx_vis + Xc * fx_vis / Zc)
            py = int(cy_vis + Yc * fy_vis / Zc)
            if 0 <= px < vis_image.shape[1] and 0 <= py < vis_image.shape[0]:
                center_pt = (px, py)
            else:
                center_pt = ((x1 + x2) // 2, (y1 + y2) // 2)
        else:
            center_pt = ((x1 + x2) // 2, (y1 + y2) // 2)
        cv2.circle(vis_image, center_pt, 2, (0, 0, 255), -1)
        cv2.circle(vis_image, center_pt, 4, (0, 0, 255), 1)

    # LINE row with inter-valve distances (in back-plate/world frame)
    line_row = {
        'Valve': 'LINE', 'X_mm': '', 'Y_mm': '', 'Z_mm': '',
        'Dist_camera_mm': '', 'Tilt_deg': '', 'Tilt_X_deg': '', 'Tilt_Y_deg': '',
    }
    for i, d in enumerate(dists_m):
        line_row[f'Dist_{i+1}_{i+2}_mm'] = f"{d * 1000:.2f}"
    for i in range(len(dists_m), 4):
        line_row[f'Dist_{i+1}_{i+2}_mm'] = ''
    line_row['Line_fit_RMS_mm'] = f"{line_rms_m * 1000:.2f}"
    line_row['Line_fit_max_mm'] = f"{line_max_m * 1000:.2f}"
    results_data.append(line_row)

    df = pd.DataFrame(results_data)
    print("\n" + df.to_string(index=False))

    csv_path = run_dir / f"results_{run_timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")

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
        for key in ("X_mm", "Y_mm", "Z_mm", "Tilt_deg", "Tilt_X_deg", "Tilt_Y_deg", "Dist_camera_mm"):
            collated_row[f"V{i}_{key}"] = r.get(key, "")
    write_header = not collated_path.exists()
    pd.DataFrame([collated_row]).to_csv(collated_path, mode="a", index=False, header=write_header)
    print(f"Collated results appended to: {collated_path}")

    print("\n" + "=" * 80)
    print("PREVIEW IMAGE")
    print("=" * 80)
    print("Press any key to close (or wait 30 seconds)")
    display_image = vis_image.copy()
    max_display_w = 1280
    if display_image.shape[1] > max_display_w:
        scale = max_display_w / display_image.shape[1]
        display_image = cv2.resize(display_image, (max_display_w, int(display_image.shape[0] * scale)))
    cv2.imshow("Results Preview", display_image)
    try:
        cv2.setWindowProperty("Results Preview", cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass
    start_wait = time.time()
    while True:
        key = cv2.waitKey(100) & 0xFF
        if key != 255:
            break
        if time.time() - start_wait > 30:
            print("  Timeout (30s) - closing preview")
            break
        try:
            if cv2.getWindowProperty("Results Preview", cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            break
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    preview_path = run_dir / "preview.jpg"
    cv2.imwrite(str(preview_path), vis_image)
    print(f"Preview saved to: {preview_path}")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    n_valves = len(filtered_valves)
    print(f"Captures: {num_captures}  ({depth_per_capture} depth frames each)")
    print(f"Valves detected: {n_valves}")
    if n_valves > 0:
        z_vals = [float(r['Z_mm']) for r in results_data if r['Valve'].startswith('V')]
        tilt_vals = [float(r['Tilt_deg']) for r in results_data if r['Valve'].startswith('V')]
        print(f"Avg depth (Z): {np.mean(z_vals):.2f} mm")
        print(f"Avg tilt: {np.mean(tilt_vals):.2f} deg")
    if dists_m:
        print(f"Consecutive distances (mm): {', '.join(f'{d*1000:.2f}' for d in dists_m)}")
        print(f"Line fit RMS: {line_rms_m*1000:.2f} mm,  max deviation: {line_max_m*1000:.2f} mm")
    print("=" * 80)
    print(f"\nAll outputs in: {run_dir}")
    print(f"  captures/ : RGB (.jpg) + depth (.npy)")
    print(f"  results_{run_timestamp}.csv, preview.jpg, log.txt")
    print("=" * 80)

    if args.s3_bucket:
        print("\n[S3] Uploading results...")
        upload_run_to_s3(args.s3_bucket, args.s3_prefix, csv_path, preview_path, collated_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
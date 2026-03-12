#!/usr/bin/env python3
"""
test_5: Same as test_4 but with constraints from constraints.py.

  - Diameter validation: per valve, reject if ellipse diameter outside 175-210 mm
  - Line straightness: warn if line fit RMS > 10 mm
  - Spacing validation: warn if any inter-valve distance outside 200-450 mm

Output format unchanged from test_4.
"""

import argparse
import cv2
import numpy as np
import time
import signal
import atexit
from itertools import product
from pathlib import Path
from datetime import datetime
from pyorbbecsdk import Pipeline, Config, Context
import sys
from typing import List, Tuple
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from advanced_ellipse_detector import AdvancedEllipseDetector, EllipseParams
from constraints import ellipse_diameter_mm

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

NUM_VALVES = 5
ROI_PADDING_PX = 10
TILT_RADIUS_PX = 100
TILT_ANGLES_DEG = [0, 120, 240]
LASER_LEVELS = [1, 2, 3, 4, 5, 6]
GEMINI_BASELINE_MM = 60.0
CALIBRATION_DIR = Path("calibration")
# Target inter-valve distances (mm): V1-V2, V2-V3, V3-V4, V4-V5
TARGET_DISTANCES_MM = [345.0, 300.0, 300.0, 300.0]
# Constraints (from constraints.py)
DIAMETER_MIN_MM = 170.0
DIAMETER_MAX_MM = 210.0
LINE_RMS_MAX_MM = 10.0
SPACING_MIN_MM = 200.0
SPACING_MAX_MM = 450.0

EXTRINSIC_ROT = np.eye(3, dtype=np.float64)
EXTRINSIC_TRANS = np.zeros(3, dtype=np.float64)


def transform_to_backplate_frame(x, y, z):
    cam = np.array([x, y, z], dtype=np.float64)
    world = EXTRINSIC_ROT @ cam + EXTRINSIC_TRANS
    return float(world[0]), float(world[1]), float(world[2])


def compute_alignment_rotation(centers_3d_m):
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
    if calib_dir is None:
        calib_dir = CALIBRATION_DIR
    calib_dir = Path(calib_dir)
    calib_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(calib_dir / "alignment_R.npy"), R)
    np.save(str(calib_dir / "alignment_centroid.npy"), centroid)
    np.save(str(calib_dir / "alignment_centers_3d.npy"), np.array(centers_3d_m))
    print(f"  Alignment calibration saved to: {calib_dir}/")


def _distance_error_mm(centers_3d, target_mm=None):
    """Compute sum of squared errors between measured and target inter-valve distances (mm)."""
    if target_mm is None:
        target_mm = TARGET_DISTANCES_MM
    n = len(centers_3d)
    if n < 2 or len(target_mm) < n - 1:
        return float('inf')
    err = 0.0
    for i in range(n - 1):
        d_m = float(np.linalg.norm(np.array(centers_3d[i + 1]) - np.array(centers_3d[i])))
        d_mm = d_m * 1000.0
        err += (d_mm - target_mm[i]) ** 2
    return err


def _select_lasers_by_distance(per_valve_per_level_3d, n_valves, target_mm=None):
    """
    Brute-force search: pick laser level per valve to minimize distance error vs target.
    per_valve_per_level_3d[vi][level] = (x, y, z) in meters.
    Returns best_laser_per_valve: dict[vi] -> level.
    """
    if target_mm is None:
        target_mm = TARGET_DISTANCES_MM
    best_combo = None
    best_err = float('inf')
    levels_list = [LASER_LEVELS] * n_valves
    for combo in product(*levels_list):
        centers = []
        valid = True
        for vi in range(n_valves):
            level = combo[vi]
            if vi not in per_valve_per_level_3d or level not in per_valve_per_level_3d[vi]:
                valid = False
                break
            centers.append(per_valve_per_level_3d[vi][level])
        if not valid or len(centers) != n_valves:
            continue
        err = _distance_error_mm(centers, target_mm)
        if err < best_err:
            best_err = err
            best_combo = list(combo)
    if best_combo is None:
        return {}
    return {vi: best_combo[vi] for vi in range(n_valves)}


def compute_line_metrics(centers_3d):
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


# \u2500\u2500 Camera helpers \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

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
            sensor_map = {'OB_SENSOR_COLOR': 'COLOR_SENSOR', 'OB_SENSOR_DEPTH': 'DEPTH_SENSOR'}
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
    try:
        cp = pipeline.get_camera_param()
        ir_fx = cp.depth_intrinsic.fx
        return float(ir_fx) if ir_fx > 0 else None
    except Exception:
        return None


def get_baseline_mm(pipeline):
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


# \u2500\u2500 Depth sampling \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

def bilinear_depth(depth_map, x, y):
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
    vals = np.array([depth_map[y0, x0], depth_map[y0, x1],
                     depth_map[y1, x0], depth_map[y1, x1]], dtype=np.float32)
    weights = np.array([(1 - fx_w) * (1 - fy_w), fx_w * (1 - fy_w),
                        (1 - fx_w) * fy_w, fx_w * fy_w], dtype=np.float32)
    valid = vals > 0
    if not np.any(valid):
        return 0.0
    return float(np.sum(vals[valid] * weights[valid]) / np.sum(weights[valid]))


def depth_at_closest_valid_pixel(depth_map, cx, cy, half=4):
    h, w = depth_map.shape
    cix, ciy = int(round(cx)), int(round(cy))
    best_d2 = float('inf')
    best_depth = 0.0
    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            iy, ix = ciy + dy, cix + dx
            if 0 <= iy < h and 0 <= ix < w:
                d_val = depth_map[iy, ix]
                if d_val > 0:
                    dist_sq = (ix + 0.5 - cx) ** 2 + (iy + 0.5 - cy) ** 2
                    if dist_sq < best_d2:
                        best_d2 = dist_sq
                        best_depth = float(d_val)
    return best_depth


def disparity_plane_depth(depth_map, cx, cy, ir_fx, baseline_mm, half=4):
    h, w = depth_map.shape
    cix, ciy = int(round(cx)), int(round(cy))
    xs, ys, disps = [], [], []
    fb = ir_fx * baseline_mm
    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            iy, ix = ciy + dy, cix + dx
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


def calculate_3d_position(cx_img, cy_img, depth_map, fx, fy, cx_intr, cy_intr,
                          ir_fx=None, baseline_mm=None):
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


def calculate_tilt_3point(depth_map, cx_img, cy_img, fx, fy, cx_intr, cy_intr,
                          radius_px=TILT_RADIUS_PX, angles_deg=None):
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


# \u2500\u2500 Box helpers \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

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


# \u2500\u2500 Utility \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

class TeeOutput:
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


def _signal_handler(sig, frame):
    print("\n\n  Interrupted (Ctrl+C).  Cleaning up...")
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass
    sys.exit(1)


def _collect_depth_stack(pipeline, depth_scale, n_frames):
    stack = []
    attempts = 0
    max_attempts = n_frames * 5 + 50
    while len(stack) < n_frames and attempts < max_attempts:
        fs = pipeline.wait_for_frames(100)
        attempts += 1
        if fs is None:
            continue
        df = fs.get_depth_frame()
        if df is None:
            continue
        d = process_depth_frame(df, depth_scale)
        if d is not None:
            stack.append(d)
    return stack


def _median_depth_map(depth_stack):
    if not depth_stack:
        return None
    arr = np.stack(depth_stack, axis=0).astype(np.float32)
    arr[arr <= 0] = np.nan
    with np.errstate(all='ignore'):
        pixel_median = np.nanmedian(arr, axis=0)
        pixel_mad = np.nanmedian(np.abs(arr - pixel_median[np.newaxis, :, :]), axis=0)
        threshold = np.maximum(3.0 * pixel_mad / 0.6745, 5.0)
        deviation = np.abs(arr - pixel_median[np.newaxis, :, :])
        arr[deviation > threshold[np.newaxis, :, :]] = np.nan
        med = np.nanmedian(arr, axis=0).astype(np.float32)
    med = np.nan_to_num(med, nan=0.0)
    return med


def _build_results_table(detections, depth_map, fx, fy, cx_intr, cy_intr,
                         ir_fx, baseline_mm, tilt_radius):
    """Build Gemini-format results_data list from detections + depth map."""
    results_data = []
    centers_3d = []
    for vi, det in enumerate(detections):
        ecx, ecy = det['center']
        pos = calculate_3d_position(ecx, ecy, depth_map, fx, fy, cx_intr, cy_intr,
                                    ir_fx=ir_fx, baseline_mm=baseline_mm)
        if pos is None or pos[2] <= 0:
            continue
        tilt, tx, ty = calculate_tilt_3point(depth_map, ecx, ecy, fx, fy, cx_intr, cy_intr,
                                             radius_px=tilt_radius)
        x, y, z = pos
        wx, wy, wz = transform_to_backplate_frame(x, y, z)
        dist_cam = np.sqrt(x**2 + y**2 + z**2) * 1000.0
        centers_3d.append((x, y, z))
        results_data.append({
            'Valve': f'V{vi+1}',
            'X_mm': f'{wx*1000:.2f}', 'Y_mm': f'{wy*1000:.2f}', 'Z_mm': f'{wz*1000:.2f}',
            'Dist_camera_mm': f'{dist_cam:.2f}',
            'Tilt_deg': f'{tilt:.2f}', 'Tilt_X_deg': f'{tx:.2f}', 'Tilt_Y_deg': f'{ty:.2f}',
        })
    centers_world = [transform_to_backplate_frame(*c) for c in centers_3d]
    dists_m, rms_m, max_m = compute_line_metrics(centers_world)
    line_row = {'Valve': 'LINE', 'X_mm': '', 'Y_mm': '', 'Z_mm': '',
                'Dist_camera_mm': '', 'Tilt_deg': '', 'Tilt_X_deg': '', 'Tilt_Y_deg': ''}
    for i, d in enumerate(dists_m):
        line_row[f'Dist_{i+1}_{i+2}_mm'] = f'{d*1000:.2f}'
    for i in range(len(dists_m), 4):
        line_row[f'Dist_{i+1}_{i+2}_mm'] = ''
    line_row['Line_fit_RMS_mm'] = f'{rms_m*1000:.2f}'
    line_row['Line_fit_max_mm'] = f'{max_m*1000:.2f}'
    results_data.append(line_row)
    return results_data, centers_3d


# \u2500\u2500 Main \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

def main():
    parser = argparse.ArgumentParser(description="Calibration: laser sweep + alignment")
    parser.add_argument("--model", "-m", type=str, default=None, help="YOLO model path")
    parser.add_argument("--tilt-radius", type=int, default=TILT_RADIUS_PX)
    args = parser.parse_args()
    tilt_radius = max(10, args.tilt_radius)

    if not HAS_OB:
        print("pyorbbecsdk not available.")
        return 1

    print("\n--- Calibration Configuration ---")
    while True:
        try:
            depth_frames = int(input("  Depth frames per laser level (5-60): "))
            depth_frames = max(5, min(depth_frames, 60))
            break
        except (ValueError, EOFError):
            print("  Please enter a valid integer.")
    print("---")

    signal.signal(signal.SIGINT, _signal_handler)

    # \u2500\u2500 Run directory \u2500\u2500
    base_dir = Path("calibration_runs")
    base_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / f"calib_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.txt"
    tee = TeeOutput(log_path)
    sys.stdout = tee

    def _restore_stdout():
        sys.stdout = tee.terminal
        tee.close()
    atexit.register(_restore_stdout)

    print("=" * 80)
    print("CALIBRATION: LASER SWEEP + ALIGNMENT")
    print("=" * 80)
    print(f"Laser levels: {LASER_LEVELS}")
    print(f"Depth frames per laser: {depth_frames}")
    print(f"Run dir: {run_dir}")

    # \u2500\u2500 Camera init \u2500\u2500
    print("\n[1] Initializing camera...")
    try:
        context = Context()
        devices = context.query_devices()
    except RuntimeError as e:
        print(f"Camera context/query failed: {e}")
        _print_uvc_hint()
        return 1
    if not devices:
        print("No Gemini camera found.")
        return 1
    try:
        device = devices[0]
        pipeline = Pipeline(device)
    except (RuntimeError, OBError) as e:
        print(f"Camera open failed: {e}")
        _print_uvc_hint()
        return 1

    # High Accuracy mode
    try:
        mode_list = device.get_depth_work_mode_list()
        for i in range(mode_list.get_count()):
            m = mode_list.get_depth_work_mode_by_index(i)
            name = m.name if hasattr(m, 'name') else str(m)
            if "high" in name.lower() and "accuracy" in name.lower():
                device.set_depth_work_mode(name)
                print(f"  Depth work mode: {name}")
                break
    except Exception:
        pass

    config = Config()
    target_w, target_h = 1280, 800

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
    config.enable_stream(color_profile)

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
    config.enable_stream(depth_profile)

    if HAS_OB and OBAlignMode is not None:
        try:
            config.set_align_mode(OBAlignMode.SW_MODE)
        except Exception:
            pass

    try:
        pipeline.start(config)
    except (RuntimeError, OBError) as e:
        err_str = str(e).lower()
        if "d2c" in err_str or "not support" in err_str:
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
        print("  Stabilizing laser projector...")
        time.sleep(2)
    except Exception:
        pass

    try:
        depth_scale = device.get_depth_scale()
        if not depth_scale:
            depth_scale = 0.001
    except Exception:
        depth_scale = 0.001
    print(f"  Depth scale: {depth_scale}")

    # Intrinsics
    K, D = get_camera_intrinsics_and_distortion(pipeline)
    if K is not None:
        fx, fy = K[0, 0], K[1, 1]
        cx_intr, cy_intr = K[0, 2], K[1, 2]
        print(f"  Intrinsics: fx={fx:.2f} fy={fy:.2f} cx={cx_intr:.2f} cy={cy_intr:.2f}")
    else:
        fx, fy = 611.71, 611.74
        cx_intr, cy_intr = 639.72, 360.88
        print(f"  Intrinsics: defaults")

    ir_fx = get_ir_fx(pipeline)
    baseline_mm = get_baseline_mm(pipeline)
    print(f"  IR fx: {ir_fx}  Baseline: {baseline_mm:.1f} mm")

    # Undistortion maps
    undistort_map1 = undistort_map2 = None

    # \u2500\u2500 Load YOLO + ellipse \u2500\u2500
    print("\n[2] Loading models...")
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir if (script_dir / "models").exists() else script_dir.parent
    if args.model:
        model_str = args.model
    else:
        best_local = project_root / "models" / "Yolo26.pt"
        model_str = str(best_local) if best_local.exists() else "yolo26n-seg.pt"
    from ultralytics import YOLO
    yolo_model = YOLO(model_str)
    print(f"  Model: {model_str}")
    ellipse_detector = AdvancedEllipseDetector()

    # Warm-up
    print("\n[3] Warming up (100 frames)...")
    for _ in range(100):
        pipeline.wait_for_frames(100)


    # \u2500\u2500 Grab one RGB for valve detection \u2500\u2500 
    print("\n[4] Capturing RGB for valve detection...")
    rgb = None
    for attempt in range(3):
        for _ in range(30):
            fs = pipeline.wait_for_frames(100)
            if fs is None:
                continue
            cf = fs.get_color_frame()
            if cf is not None:
                rgb = process_color_frame(cf)
                if rgb is not None:
                    break
        if rgb is not None:
                    break
    if rgb is None:
        print("  RGB capture failed.")
        pipeline.stop()
        return 1

    # Undistort RGB
    if K is not None and undistort_map1 is None:
        h_img, w_img = rgb.shape[:2]
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w_img, h_img), 0)
        undistort_map1, undistort_map2 = cv2.initUndistortRectifyMap(
            K, D, None, new_K, (w_img, h_img), cv2.CV_32FC1)
        fx, fy = new_K[0, 0], new_K[1, 1]
        cx_intr, cy_intr = new_K[0, 2], new_K[1, 2]
    if undistort_map1 is not None:
        rgb = cv2.remap(rgb, undistort_map1, undistort_map2, cv2.INTER_LINEAR)

    cv2.imwrite(str(run_dir / "calibration_rgb.jpg"), rgb)

    # \u2500\u2500 Detect valves \u2500\u2500
    results = yolo_model(rgb, conf=0.50, iou=0.7, max_det=15, verbose=False)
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
        print("  No valves detected. Cannot calibrate.")
        pipeline.stop()
        return 1

    pad = ROI_PADDING_PX
    detections = []
    for box_tuple in selected:
        fx1, fy1, fx2, fy2, conf, mask = box_tuple
        ix1 = max(0, int(np.floor(fx1)) - pad)
        iy1 = max(0, int(np.floor(fy1)) - pad)
        ix2 = min(rgb.shape[1], int(np.ceil(fx2)) + pad)
        iy2 = min(rgb.shape[0], int(np.ceil(fy2)) + pad)
        rgb_roi = rgb[iy1:iy2, ix1:ix2].copy()
        if rgb_roi.size == 0:
            continue
        if mask is not None:
            mask_h, mask_w = mask.shape[:2]
            mx1 = max(0, min(mask_w, ix1))
            mx2 = max(0, min(mask_w, ix2))
            my1 = max(0, min(mask_h, iy1))
            my2 = max(0, min(mask_h, iy2))
            mask_roi = mask[my1:my2, mx1:mx2]
            if mask_roi.size > 0:
                if mask_roi.shape[:2] != rgb_roi.shape[:2]:
                    mask_roi = cv2.resize(mask_roi, (rgb_roi.shape[1], rgb_roi.shape[0]),
                                         interpolation=cv2.INTER_NEAREST)
                rgb_roi[(mask_roi > 0.5).astype(np.uint8) == 0] = 0
        ellipse_result, _ = ellipse_detector.detect(rgb_roi)
        if ellipse_result is not None:
            ecx = ellipse_result.center[0] + ix1
            ecy = ellipse_result.center[1] + iy1
            e_axes = (ellipse_result.axes[0], ellipse_result.axes[1])
        else:
            ecx = (fx1 + fx2) / 2.0
            ecy = (fy1 + fy2) / 2.0
            e_axes = (fx2 - fx1, fy2 - fy1)
        detections.append({
            'box': (fx1, fy1, fx2, fy2), 'center': (ecx, ecy), 'conf': conf,
            'ellipse_axes': e_axes,
        })
    detections.sort(key=lambda d: d['center'][0])
    print(f"  Valve centres found: {len(detections)}")
    
    for vi, det in enumerate(detections):
        print(f"    V{vi+1}: ({det['center'][0]:.1f}, {det['center'][1]:.1f})  conf={det['conf']:.2f}")

    # \u2500\u2500 Laser sweep \u2500\u2500
    print("\n" + "=" * 80)
    print(f"LASER SWEEP: {len(LASER_LEVELS)} levels x {depth_frames} depth frames")
    print("=" * 80)

    per_valve_per_level = {vi: {} for vi in range(len(detections))}
    level_depth_maps = {}
    level_results = {}

    for level in LASER_LEVELS:
        print("\n" + chr(0x2500) * 80)
        print(f"LASER LEVEL {level}")
        print(chr(0x2500) * 80)

        try:
            device.set_int_property(OBPropertyID.OB_PROP_LASER_CONTROL_INT, level)
            energy_prop = getattr(OBPropertyID, 'OB_PROP_LASER_ENERGY_LEVEL_INT', None)
            if energy_prop is not None:
                device.set_int_property(energy_prop, level)
        except Exception as e:
            print(f"  Laser {level} set failed: {e}")

        # Settle frames after laser change
        for _ in range(10):
            pipeline.wait_for_frames(50)
        time.sleep(0.3)

        depth_stack = _collect_depth_stack(pipeline, depth_scale, depth_frames)
        print(f"  Collected {len(depth_stack)} depth frames")

        if not depth_stack:
            print("  No depth frames; skipping laser level")
            continue

        med_map = _median_depth_map(depth_stack)
        if med_map is None:
            continue

        # Undistort depth
        if undistort_map1 is not None:
            med_map = cv2.remap(med_map, undistort_map1, undistort_map2, cv2.INTER_NEAREST)
        if med_map.shape[:2] != rgb.shape[:2]:
            med_map = cv2.resize(med_map, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

        level_depth_maps[level] = med_map

        # Per-valve variance at center across raw depth frames
        for vi, det in enumerate(detections):
            cx, cy = det['center']
            vals = []
            for d_frame in depth_stack:
                dm = d_frame
                if undistort_map1 is not None:
                    dm = cv2.remap(dm, undistort_map1, undistort_map2, cv2.INTER_NEAREST)
                if dm.shape[:2] != rgb.shape[:2]:
                    dm = cv2.resize(dm, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                z = depth_at_closest_valid_pixel(dm, cx, cy, half=4)
                if z > 0:
                    vals.append(z)
            per_valve_per_level[vi][level] = vals

        # Build and print results table for this laser level
        rd, c3d = _build_results_table(detections, med_map, fx, fy, cx_intr, cy_intr,
                                       ir_fx, baseline_mm, tilt_radius)
        level_results[level] = (rd, c3d)
        df = pd.DataFrame(rd)
        print(f"\n{df.to_string(index=False)}")

    # \u2500\u2500 Build per-valve 3D positions for each laser level \u2500\u2500
    per_valve_per_level_3d = {vi: {} for vi in range(len(detections))}
    for vi, det in enumerate(detections):
        ecx, ecy = det['center']
        for level in LASER_LEVELS:
            if level not in level_depth_maps:
                continue
            pos = calculate_3d_position(ecx, ecy, level_depth_maps[level], fx, fy, cx_intr, cy_intr,
                                       ir_fx=ir_fx, baseline_mm=baseline_mm)
            if pos is not None and pos[2] > 0:
                per_valve_per_level_3d[vi][level] = pos

    # \u2500\u2500 Select laser levels to match target distances (345, 300, 300, 300 mm) \u2500\u2500
    print("\n" + "=" * 80)
    print("LASER SELECTION (target distances: " + ", ".join(f"{t:.0f}" for t in TARGET_DISTANCES_MM) + " mm)")
    print("=" * 80)
    best_laser_per_valve = _select_lasers_by_distance(per_valve_per_level_3d, len(detections))
    if not best_laser_per_valve:
        print("  No valid combination found; falling back to variance-based selection.")
        for vi in range(len(detections)):
            best_var = float('inf')
            best_level = None
            for level in LASER_LEVELS:
                vals = per_valve_per_level[vi].get(level, [])
                if len(vals) > 1:
                    var = float(np.var(vals))
                    if var < best_var:
                        best_var = var
                        best_level = level
            if best_level is not None:
                best_laser_per_valve[vi] = best_level
    for vi in range(len(detections)):
        lev = best_laser_per_valve.get(vi, "?")
        print(f"  V{vi+1}: laser {lev}")
    if best_laser_per_valve:
        centers_sel = [per_valve_per_level_3d[vi][best_laser_per_valve[vi]] for vi in range(len(detections)) if vi in best_laser_per_valve and best_laser_per_valve[vi] in per_valve_per_level_3d[vi]]
        if len(centers_sel) == len(detections):
            dists_sel = [1000.0 * np.linalg.norm(np.array(centers_sel[i+1]) - np.array(centers_sel[i])) for i in range(len(centers_sel)-1)]
            print("  Achieved distances (mm): " + ", ".join(f"{d:.1f}" for d in dists_sel))
            print("  Target distances (mm):  " + ", ".join(f"{t:.1f}" for t in TARGET_DISTANCES_MM))

    # \u2500\u2500 Per-valve variance summary (informational) \u2500\u2500
    print("\n" + "=" * 80)
    print("PER-VALVE DEPTH VARIANCE BY LASER LEVEL")
    print("=" * 80)
    for vi, det in enumerate(detections):
        sel = best_laser_per_valve.get(vi)
        print(f"\n  Valve {vi+1} (center={det['center'][0]:.1f}, {det['center'][1]:.1f}) selected=laser {sel}:")
        for level in LASER_LEVELS:
            vals = per_valve_per_level[vi].get(level, [])
            if len(vals) > 1:
                var = float(np.var(vals))
                mean = float(np.mean(vals))
                med = float(np.median(vals))
                std = float(np.std(vals))
            else:
                var = float('inf')
                mean = med = std = 0.0
            marker = " <--" if level == sel else ""
            print(f"    Laser {level}: var={var:10.2f} mm std={std:6.2f} mm  "
                  f"mean={mean:8.2f} mm  median={med:8.2f} mm  (n={len(vals)}){marker}")

    # \u2500\u2500 Final 3D positions using distance-optimized laser selection \u2500\u2500
    print("\n" + "=" * 80)
    print("=" * 80)

    final_centers_3d = []
    final_results = []
    for vi, det in enumerate(detections):
        best_level = best_laser_per_valve.get(vi)
        if best_level is None or best_level not in level_depth_maps:
            continue
        best_map = level_depth_maps[best_level]
        ecx, ecy = det['center']
        pos = calculate_3d_position(ecx, ecy, best_map, fx, fy, cx_intr, cy_intr,
                                    ir_fx=ir_fx, baseline_mm=baseline_mm)
        if pos is None or pos[2] <= 0:
            continue
        d_plane = disparity_plane_depth(best_map, ecx, ecy, ir_fx or fx, baseline_mm or GEMINI_BASELINE_MM, half=4)
        d_raw = depth_at_closest_valid_pixel(best_map, ecx, ecy, half=4)
        d_mm = d_plane if d_plane > 0 else d_raw
        if d_mm > 0 and 'ellipse_axes' in det:
            diam_x, diam_y = ellipse_diameter_mm(det['ellipse_axes'], d_mm, fx, fy)
            diameter_avg = (diam_x + diam_y) / 2.0
            if diameter_avg < DIAMETER_MIN_MM or diameter_avg > DIAMETER_MAX_MM:
                print(f"  V{vi+1} skipped: diameter {diameter_avg:.1f} mm (valid: {DIAMETER_MIN_MM}-{DIAMETER_MAX_MM})")
                continue
        tilt, tx, ty = calculate_tilt_3point(best_map, ecx, ecy, fx, fy, cx_intr, cy_intr,
                                             radius_px=tilt_radius)
        x, y, z = pos
        dist_cam = np.sqrt(x**2 + y**2 + z**2) * 1000.0
        final_centers_3d.append((x, y, z))
        final_results.append({
            'Valve': f'V{vi+1}',
            'Best_Laser': best_level,
            'X_mm': f'{x*1000:.2f}', 'Y_mm': f'{y*1000:.2f}', 'Z_mm': f'{z*1000:.2f}',
            'Dist_camera_mm': f'{dist_cam:.2f}',
            'Depth_plane_mm': f'{d_plane:.2f}', 'Depth_raw_mm': f'{d_raw:.2f}',
            'Tilt_deg': f'{tilt:.2f}', 'Tilt_X_deg': f'{tx:.2f}', 'Tilt_Y_deg': f'{ty:.2f}',
        })

    if not final_results:
        print("  No valid results. Cannot calibrate.")
        pipeline.stop()
        return 1

    dists_m, rms_m, max_m = compute_line_metrics(final_centers_3d)
    rms_mm = rms_m * 1000.0
    if rms_mm > LINE_RMS_MAX_MM:
        print(f"  [CONSTRAINT] Line straightness: RMS {rms_mm:.2f} mm exceeds {LINE_RMS_MAX_MM} mm")
    for i, d in enumerate(dists_m):
        d_mm = d * 1000.0
        if d_mm < SPACING_MIN_MM or d_mm > SPACING_MAX_MM:
            print(f"  [CONSTRAINT] Spacing V{i+1}-V{i+2}: {d_mm:.2f} mm outside {SPACING_MIN_MM}-{SPACING_MAX_MM} mm")
    line_row = {'Valve': 'LINE', 'Best_Laser': '',
                'X_mm': '', 'Y_mm': '', 'Z_mm': '', 'Dist_camera_mm': '',
                'Depth_plane_mm': '', 'Depth_raw_mm': '',
                'Tilt_deg': '', 'Tilt_X_deg': '', 'Tilt_Y_deg': ''}
    for i, d in enumerate(dists_m):
        line_row[f'Dist_{i+1}_{i+2}_mm'] = f'{d*1000:.2f}'
    for i in range(len(dists_m), 4):
        line_row[f'Dist_{i+1}_{i+2}_mm'] = ''
    line_row['Line_fit_RMS_mm'] = f'{rms_m*1000:.2f}'
    line_row['Line_fit_max_mm'] = f'{max_m*1000:.2f}'
    final_results.append(line_row)

    df_final = pd.DataFrame(final_results)
    print(f"\n{df_final.to_string(index=False)}")

    csv_path = run_dir / f"calibration_results_{ts}.csv"
    df_final.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")

    # \u2500\u2500 Compute and save alignment calibration \u2500\u2500
    if len(final_centers_3d) >= 2:
        print("\n" + "=" * 80)
        print("COMPUTING ALIGNMENT CALIBRATION")
        print("=" * 80)

        ys_before = [c[1] * 1000 for c in final_centers_3d]
        print(f"  Y values before alignment (mm): {[f'{y:.2f}' for y in ys_before]}")
        print(f"  Y spread before: {max(ys_before)-min(ys_before):.2f} mm")

        R, centroid = compute_alignment_rotation(final_centers_3d)
        print(f"\n  Rotation matrix R:")
        for row in R:
            print(f"    [{row[0]:+.8f}  {row[1]:+.8f}  {row[2]:+.8f}]")
        print(f"  Centroid (m): ({centroid[0]:.6f}, {centroid[1]:.6f}, {centroid[2]:.6f})")

        ys_after = [(R @ np.array(c))[1] * 1000 for c in final_centers_3d]
        print(f"\n  Y values after alignment (mm): {[f'{y:.2f}' for y in ys_after]}")
        print(f"  Y spread after: {max(ys_after)-min(ys_after):.2f} mm")

        save_alignment_calibration(R, centroid, final_centers_3d)
        print(f"\n  Calibration saved. test_2.py will auto-load from {CALIBRATION_DIR}/")
    else:
        print("\n  Not enough valves for alignment calibration (need >= 2)")

    pipeline.stop()

    # \u2500\u2500 Preview \u2500\u2500
    vis_image = rgb.copy()
    for vi, det in enumerate(detections):
        ecx, ecy = det['center']
        cv2.circle(vis_image, (int(ecx), int(ecy)), 5, (0, 0, 255), -1)
        cv2.putText(vis_image, f'V{vi+1}', (int(ecx)+8, int(ecy)-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    preview_path = run_dir / "preview.jpg"
    cv2.imwrite(str(preview_path), vis_image)

    print("\n" + "=" * 80)
    print("PREVIEW")
    print("=" * 80)
    print("Press any key to close (or wait 30s)")
    display = vis_image.copy()
    if display.shape[1] > 1280:
        s = 1280 / display.shape[1]
        display = cv2.resize(display, (1280, int(display.shape[0] * s)))
    cv2.imshow("Calibration Preview", display)
    try:
        cv2.setWindowProperty("Calibration Preview", cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass
    t0 = time.time()
    while True:
        key = cv2.waitKey(100) & 0xFF
        if key != 255:
            break
        if time.time() - t0 > 30:
            break
        try:
            if cv2.getWindowProperty("Calibration Preview", cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            break
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    print(f"Preview saved to: {preview_path}")

    print("\n" + "=" * 80)
    print("CALIBRATION COMPLETE")
    print("=" * 80)
    print(f"Outputs in: {run_dir}")
    print(f"Alignment calibration in: {CALIBRATION_DIR}/")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())

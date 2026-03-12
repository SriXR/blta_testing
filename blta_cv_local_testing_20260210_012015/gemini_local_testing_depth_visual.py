#!/usr/bin/env python3
"""
Depth ROI visualizer – all valves, per-pixel median depth from N frames,
ellipse-based subpixel center (AdvancedEllipseDetector), bilinear depth
sampling, lens undistortion.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from pyorbbecsdk import Pipeline, Config, Context

sys.path.insert(0, str(Path(__file__).parent))
from advanced_ellipse_detector import AdvancedEllipseDetector, EllipseParams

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
ROI_PADDING_PX = 35
# Number of depth frames for temporal filter (per-pixel median + MAD outlier rejection)
DEPTH_FRAMES = 15


# ── helpers ──────────────────────────────────────────────────────────────

def _print_uvc_hint():
    print("\nUVC open failed (e.g. -6) usually means:")
    print("  - Another app has the camera open (close Orbbec Viewer, other tools).")
    print("  - Permission denied: add udev rules or run with sudo (see Orbbec SDK docs).")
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
    except Exception as e:
        print(f"Error getting frame: {e}")
        return None
    data = np.asanyarray(color_frame.get_data())
    expected = width * height * 3
    try:
        if HAS_OB:
            if color_format == OBFormat.RGB:
                if data.size != expected:
                    return None
                image = data.reshape((height, width, 3))
                return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            elif color_format == OBFormat.BGR:
                if data.size != expected:
                    return None
                return data.reshape((height, width, 3)).copy()
            elif color_format == OBFormat.MJPG:
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                return image
            else:
                if data.size == expected:
                    image = data.reshape((height, width, 3))
                    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                elif data.size < expected * 0.5:
                    return cv2.imdecode(data, cv2.IMREAD_COLOR)
                return None
        else:
            if data.size == expected:
                image = data.reshape((height, width, 3))
                return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            elif data.size < expected * 0.5:
                return cv2.imdecode(data, cv2.IMREAD_COLOR)
            return None
    except Exception as e:
        print(f"Color frame error: {e}")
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
    except Exception as e:
        print(f"Depth frame error: {e}")
        return None
    return depth_mm


def get_camera_intrinsics_and_distortion(pipeline):
    """Return (camera_matrix, dist_coeffs) from device, or None on failure."""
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
    fx = x - x0
    fy = y - y0
    vals = np.array([
        depth_map[y0, x0], depth_map[y0, x1],
        depth_map[y1, x0], depth_map[y1, x1],
    ], dtype=np.float32)
    weights = np.array([
        (1 - fx) * (1 - fy), fx * (1 - fy),
        (1 - fx) * fy,       fx * fy,
    ], dtype=np.float32)
    valid = vals > 0
    if not np.any(valid):
        return 0.0
    return float(np.sum(vals[valid] * weights[valid]) / np.sum(weights[valid]))


def depth_at_closest_valid_pixel(depth_map, cx, cy, half=5):
    """
    In a (2*half+1)x(2*half+1) grid around (cx, cy), find the valid pixel (depth > 0)
    closest to the subpixel center and return its depth. If none valid, return 0.
    half=10 -> 21x21 grid.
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
                    # distance from pixel center (ix+0.5, iy+0.5) to (cx, cy)
                    dist_sq = (ix + 0.5 - cx) ** 2 + (iy + 0.5 - cy) ** 2
                    if dist_sq < best_d2:
                        best_d2 = dist_sq
                        best_depth = float(d_val)
    return best_depth


# ── box helpers ──────────────────────────────────────────────────────────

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
        is_inner = False
        for j, other in enumerate(boxes_list):
            if i == j:
                continue
            if _box_inside(box_a, other[:4]):
                is_inner = True
                break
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


# ── main ─────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Depth ROI visualizer (median of N depth frames, subpixel center)")
    print("=" * 60)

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

    # Set depth work mode to High Accuracy (same as gemini_camera_params.py)
    try:
        mode_list = device.get_depth_work_mode_list()
        for i in range(mode_list.get_count()):
            m = mode_list.get_depth_work_mode_by_index(i)
            name = m.name if hasattr(m, 'name') else str(m)
            if "high" in name.lower() and "accuracy" in name.lower():
                device.set_depth_work_mode(name)
                break
    except Exception:
        pass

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
        try:
            color_profile = profile_list.get_video_stream_profile(target_w, target_h, getattr(pipeline, 'OB_FORMAT_RGB888', None), 30)
        except Exception:
            pass
    if color_profile is None:
        color_profile = get_default_profile(profile_list)
        print("Color: default (1280x800 not available)")
    else:
        print(f"Color: {target_w}x{target_h}")
    config.enable_stream(color_profile)

    sensor_depth = get_sensor_type(pipeline, 'OB_SENSOR_DEPTH')
    depth_profile_list = pipeline.get_stream_profile_list(sensor_depth)
    depth_profile = None
    depth_fmt = getattr(OBFormat, 'Y16', None) if HAS_OB else None
    if depth_fmt is None:
        depth_fmt = getattr(pipeline, 'OB_FORMAT_Y16', None)
    if depth_fmt is not None:
        try:
            depth_profile = depth_profile_list.get_video_stream_profile(target_w, target_h, depth_fmt, 30)
        except Exception:
            pass
    if depth_profile is None:
        depth_profile = get_default_profile(depth_profile_list)
        print("Depth: default (1280x800 not available)")
    else:
        print(f"Depth: {target_w}x{target_h}")
    config.enable_stream(depth_profile)
    # Print actual depth stream in use
    try:
        dw = depth_profile.get_width()
        dh = depth_profile.get_height()
        dfps = depth_profile.get_fps()
        print(f"Depth stream in use: {dw}x{dh} @ {dfps}fps")
    except Exception:
        print("Depth stream in use: (unknown)")

    # D2C software alignment (OBAlignMode.SW_MODE)
    if HAS_OB and OBAlignMode is not None:
        config.set_align_mode(OBAlignMode.SW_MODE)
        print("Alignment: D2C (software)")
    else:
        print("Alignment: not available (OBAlignMode not imported)")
    try:
        pipeline.start(config)
    except (RuntimeError, OBError) as e:
        err_str = str(e).lower()
        if "d2c" in err_str or "not support" in err_str:
            print("Alignment not supported for this profile. Retrying without alignment.")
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
            prop = OBPropertyID.OB_PROP_LASER_CONTROL_INT

            if device.is_property_supported(prop, 3):
                print("Laser property supported")

                range_info = device.get_int_property_range(prop)
                print(f"Laser range: {range_info.min} to {range_info.max}")

                current = device.get_int_property(prop)
                print(f"Current laser level: {current}")

                try:
                    device.set_int_property(prop, 3)
                    print("Laser set to 3")
                except Exception as e:
                    print(f"Laser not writable: {e}")
            else:
                print("Laser property NOT supported")

        except Exception as e:
            print(f"Laser debug failed: {e}")

    # Depth scale
    try:
        depth_scale = device.get_depth_scale()
        if depth_scale is None or depth_scale == 0:
            depth_scale = 0.001
    except Exception:
        depth_scale = 0.001
    print(f"Depth scale: {depth_scale}")

    # Camera parameters (same as gemini_camera_params.py)
    info = device.get_device_info()
    print(f"\n--- Camera (used) ---")
    print(f"  Device: {info.get_name()} (S/N: {info.get_serial_number()})")
    try:
        dw = depth_profile.get_width()
        dh = depth_profile.get_height()
        dfps = depth_profile.get_fps()
        print(f"  Depth stream in use: {dw}x{dh} @ {dfps}fps")
    except Exception:
        print(f"  Depth stream in use: (unknown)")
    print("\n--- Depth Work Mode ---")
    try:
        current_mode = device.get_depth_work_mode()
        print(f"  Current: {current_mode}")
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
                if "BOOL" in prop_name:
                    val = device.get_bool_property(prop)
                else:
                    val = device.get_int_property(prop)
                print(f"  {label}: {val}")
            except Exception:
                pass
    else:
        print("  (OBPropertyID not available)")
    print("\n--- Depth Stream Profiles ---")
    try:
        profiles = pipeline.get_stream_profile_list(sensor_depth)
        count = profiles.get_count()
        for i in range(count):
            p = profiles.get_stream_profile_by_index(i)
            if hasattr(p, 'get_width'):
                print(f"  [{i:2d}] {p.get_width()}x{p.get_height()}  {p.get_format()}  {p.get_fps()}fps")
            else:
                print(f"  [{i:2d}] {p}")
    except Exception as e:
        print(f"  Error: {e}")

    # Camera intrinsics + distortion
    K, D = get_camera_intrinsics_and_distortion(pipeline)
    undistort_map1, undistort_map2 = None, None
    if K is not None:
        print(f"Intrinsics: fx={K[0,0]:.2f} fy={K[1,1]:.2f} cx={K[0,2]:.2f} cy={K[1,2]:.2f}")
        print(f"Distortion: k1={D[0]:.6f} k2={D[1]:.6f} p1={D[2]:.6f} p2={D[3]:.6f} k3={D[4]:.6f}")
    else:
        print("Intrinsics: not available (no undistortion)")

    # Warm-up
    for _ in range(15):
        pipeline.wait_for_frames(100)

    # Load YOLO
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir if (script_dir / "models").exists() else script_dir.parent
    """model_path = project_root / "models" / "yolo11s_5valves_trained.pt"
    if not model_path.exists():
        model_path = project_root / "models" / "yolo11s.pt"""
   
    model_path = project_root / "models" / "best.pt"
    if not model_path.exists():
        print("YOLO model not found")
        pipeline.stop()
        return 1
    from ultralytics import YOLO
    yolo_model = YOLO(str(model_path))

    print("Initializing Advanced Ellipse Detector...")
    ellipse_detector = AdvancedEllipseDetector()

    # ── Capture RGB (1 frame) + depth (N frames, per-pixel median) ──
    print(f"Capturing 1 RGB + {DEPTH_FRAMES} depth frames for per-pixel median...")
    rgb = None
    depth_stack = []
    attempts = 0
    max_attempts = DEPTH_FRAMES * 5 + 50
    while attempts < max_attempts and (rgb is None or len(depth_stack) < DEPTH_FRAMES):
        frameset = pipeline.wait_for_frames(100)
        attempts += 1
        if frameset is None:
            continue
        if rgb is None:
            cf = frameset.get_color_frame()
            if cf is not None:
                rgb = process_color_frame(cf)
        df = frameset.get_depth_frame()
        if df is not None:
            d = process_depth_frame(df, depth_scale)
            if d is not None:
                depth_stack.append(d)
    pipeline.stop()

    if rgb is None:
        print("Could not get RGB frame")
        return 1
    if not depth_stack:
        print("Could not get any depth frames")
        return 1

    # Per-pixel robust median: zero out invalid/null, reject per-pixel outliers (MAD), then median
    print(f"Computing robust per-pixel median from {len(depth_stack)} depth frames...")
    stack = np.stack(depth_stack, axis=0)  # (N, H, W)
    stack[stack == 0] = np.nan

    with np.errstate(all='ignore'):
        # Per-pixel median and MAD across frames
        pixel_median = np.nanmedian(stack, axis=0)  # (H, W)
        pixel_mad = np.nanmedian(np.abs(stack - pixel_median[np.newaxis, :, :]), axis=0)  # (H, W)
        # Threshold: 3 * MAD / 0.6745 (consistent estimator of std), min 5 mm to avoid clamping flat surfaces
        threshold = np.maximum(3.0 * pixel_mad / 0.6745, 5.0)
        # Reject values that deviate from pixel median more than threshold (sensor spikes)
        deviation = np.abs(stack - pixel_median[np.newaxis, :, :])
        stack[deviation > threshold[np.newaxis, :, :]] = np.nan
        # Final median from cleaned data
        depth = np.nanmedian(stack, axis=0).astype(np.float32)

    depth = np.nan_to_num(depth, nan=0.0)
    n_valid = np.count_nonzero(depth)
    print(f"  Valid pixels after outlier rejection: {n_valid}/{depth.size} ({100*n_valid/depth.size:.1f}%)")

    # Undistort RGB
    if K is not None:
        new_K, roi_rect = cv2.getOptimalNewCameraMatrix(K, D, (rgb.shape[1], rgb.shape[0]), 0)
        undistort_map1, undistort_map2 = cv2.initUndistortRectifyMap(K, D, None, new_K, (rgb.shape[1], rgb.shape[0]), cv2.CV_32FC1)
        rgb = cv2.remap(rgb, undistort_map1, undistort_map2, cv2.INTER_LINEAR)
        print("RGB undistorted")
    else:
        new_K = None

    # Resize depth to match RGB if needed
    if depth.shape[:2] != rgb.shape[:2]:
        depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

    # YOLO: keep float coords
    results = yolo_model(rgb, conf=0.25, iou=0.7, max_det=15, verbose=False)
    raw_boxes = []
    for box in results[0].boxes:
        coords = box.xyxy[0].cpu().numpy()
        raw_boxes.append((coords[0], coords[1], coords[2], coords[3], float(box.conf[0])))
    selected = filter_nested_boxes_and_select(raw_boxes)
    if not selected:
        print("No valves detected")
        return 1

    print(f"\nDetected {len(selected)} valve(s)")
    print("-" * 60)

    pad = ROI_PADDING_PX
    n_valves = len(selected)
    valve_data = []

    for i, (fx1, fy1, fx2, fy2, conf) in enumerate(selected):
        yolo_cx = (fx1 + fx2) / 2.0
        yolo_cy = (fy1 + fy2) / 2.0

        ix1 = max(0, int(np.floor(fx1)) - pad)
        iy1 = max(0, int(np.floor(fy1)) - pad)
        ix2 = min(rgb.shape[1], int(np.ceil(fx2)) + pad)
        iy2 = min(rgb.shape[0], int(np.ceil(fy2)) + pad)
        rgb_roi = rgb[iy1:iy2, ix1:ix2].copy()
        depth_roi = depth[iy1:iy2, ix1:ix2].copy()

        if rgb_roi.size == 0:
            continue

        # AdvancedEllipseDetector (same as gemini_local_testing.py)
        ellipse_result, intermediates = ellipse_detector.detect(rgb_roi)

        if ellipse_result is not None:
            ecx_roi, ecy_roi = ellipse_result.center
            ecx_full = ecx_roi + ix1
            ecy_full = ecy_roi + iy1
            center_src = f"ellipse (conf={ellipse_result.confidence:.0f}%)"
        else:
            ecx_full = yolo_cx
            ecy_full = yolo_cy
            ecx_roi = yolo_cx - ix1
            ecy_roi = yolo_cy - iy1
            ellipse_result = None
            center_src = "YOLO box"

        center_depth = depth_at_closest_valid_pixel(depth, ecx_full, ecy_full, half=10)
        if center_depth <= 0:
            center_depth = bilinear_depth(depth, ecx_full, ecy_full)

        valid = depth_roi[depth_roi > 0]

        print(f"Valve {i + 1}  conf={conf:.2f}")
        print(f"  ROI: ({ix1},{iy1})-({ix2},{iy2})  shape={depth_roi.shape}")
        print(f"  Center ({center_src}): ({ecx_full:.2f}, {ecy_full:.2f})")
        print(f"  Depth at center (closest valid in 21x21): {center_depth:.2f} mm")
        if len(valid) > 0:
            print(f"  ROI depth: min={valid.min():.1f} max={valid.max():.1f} median={np.median(valid):.1f} mm  valid={len(valid)}/{depth_roi.size}")
        else:
            print("  No valid depth in ROI")

        valve_data.append({
            'rgb_roi': rgb_roi,
            'depth_roi': depth_roi,
            'center_full': (ecx_full, ecy_full),
            'center_roi': (ecx_roi, ecy_roi),
            'center_depth': center_depth,
            'center_src': center_src,
            'ellipse_result': ellipse_result,
            'conf': conf,
        })

    # ── Visualization ────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(n_valves, 2, figsize=(12, 4.5 * n_valves))
        if n_valves == 1:
            axes = axes[np.newaxis, :]
        for i, vd in enumerate(valve_data):
            rgb_roi = vd['rgb_roi']
            depth_roi = vd['depth_roi']
            cx_r, cy_r = vd['center_roi']

            axes[i, 0].imshow(cv2.cvtColor(rgb_roi, cv2.COLOR_BGR2RGB))
            axes[i, 0].plot(cx_r, cy_r, 'r+', markersize=12, markeredgewidth=2)
            if vd['ellipse_result'] is not None:
                er = vd['ellipse_result']
                from matplotlib.patches import Ellipse as MplEllipse
                e_patch = MplEllipse(er.center, er.axes[0], er.axes[1], angle=er.angle,
                                     edgecolor='lime', facecolor='none', linewidth=1.5)
                axes[i, 0].add_patch(e_patch)
            axes[i, 0].set_title(f"Valve {i+1} RGB  center=({vd['center_full'][0]:.1f},{vd['center_full'][1]:.1f}) [{vd['center_src']}]")
            axes[i, 0].axis("off")

            depth_plot = depth_roi.copy()
            depth_plot[depth_plot == 0] = np.nan
            im = axes[i, 1].imshow(depth_plot, cmap="viridis")
            axes[i, 1].plot(cx_r, cy_r, 'r+', markersize=12, markeredgewidth=2)
            axes[i, 1].set_title(f"Valve {i+1} Depth (median {len(depth_stack)}f)  center={vd['center_depth']:.1f} mm")
            axes[i, 1].axis("off")
            plt.colorbar(im, ax=axes[i, 1], label="mm")
        plt.tight_layout()
        out_dir = Path("depth_visual")
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / "depth_roi_visual.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"\nSaved: {out_path}")
        plt.show()
    except Exception as e:
        print(f"Matplotlib not available or display error: {e}")
        for i, vd in enumerate(valve_data):
            depth_vis = vd['depth_roi'].copy()
            depth_vis[depth_vis == 0] = np.nanmax(vd['depth_roi']) if np.any(vd['depth_roi'] > 0) else 0
            depth_vis = np.nan_to_num(depth_vis, nan=0)
            depth_vis = cv2.normalize(depth_vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_VIRIDIS)
            cx_r, cy_r = int(round(vd['center_roi'][0])), int(round(vd['center_roi'][1]))
            cv2.drawMarker(depth_vis, (cx_r, cy_r), (0, 0, 255), cv2.MARKER_CROSS, 15, 2)
            rgb_show = vd['rgb_roi'].copy()
            cv2.drawMarker(rgb_show, (cx_r, cy_r), (0, 0, 255), cv2.MARKER_CROSS, 15, 2)
            cv2.imshow(f"Valve {i+1} RGB", rgb_show)
            cv2.imshow(f"Valve {i+1} Depth (mm)", depth_vis)
        print("Press any key to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Depth variation graphs for valve centers.

Modes:
  1. --capture-one: Capture one RGB frame from the Gemini camera and save it.
  2. --live-depth: 1 RGB frame -> get valve centers -> collect N depth frames -> plot depth at each center.
  3. --run-dir: Read saved captures from a run, plot depth variation at valve centers.

Usage:
  python depth_graphs.py --capture-one
  python depth_graphs.py --live-depth --depth-frames 30 --laser-strength 3
  python depth_graphs.py --live-depth --laser-energy-sweep   # 60 frames per laser 1-6, variance per valve, best laser
  python depth_graphs.py --run-dir test_04/run_20250117_123456_f30
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

try:
    from scipy.stats import t as student_t
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    student_t = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

try:
    from pyorbbecsdk import Pipeline, Config, Context
    from pyorbbecsdk import OBSensorType, OBAlignMode, OBFormat, OBPropertyID
    HAS_ORBBEC = True
except ImportError:
    HAS_ORBBEC = False
    OBSensorType = OBAlignMode = OBFormat = OBPropertyID = None

try:
    from pyorbbecsdk import OBError
except ImportError:
    OBError = Exception

from advanced_ellipse_detector import AdvancedEllipseDetector
from ultralytics import YOLO

ROI_PADDING_PX = 35
NUM_VALVES = 5


def _print_camera_parameters(device, pipeline):
    """Print depth work mode, laser control, and depth stream profiles to terminal."""
    try:
        info = device.get_device_info()
        print(f"\n--- Camera: {info.get_name()} (S/N: {info.get_serial_number()}) ---")
    except Exception as e:
        print(f"\n--- Camera parameters (device info: {e}) ---")

    # Depth work mode
    print("\n  Depth Work Mode:")
    try:
        mode_list = device.get_depth_work_mode_list()
        count = mode_list.get_count()
        print(f"    Available modes ({count}):")
        for i in range(count):
            m = mode_list.get_depth_work_mode_by_index(i)
            name = m.name if hasattr(m, "name") else str(m)
            print(f"      [{i}] {name}")
    except Exception as e:
        print(f"    Available modes: {e}")
        mode_list = None

    try:
        current = device.get_depth_work_mode()
        name = current.name if hasattr(current, "name") else str(current)
        print(f"    Current: {name}")
    except Exception as e:
        print(f"    Current: {e}")

    # Laser control
    print("\n  Laser Control:")
    if HAS_ORBBEC and OBPropertyID is not None:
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
                print(f"    {label}: {val}")
            except Exception:
                pass
    else:
        print("    (OBPropertyID not available)")

    # Depth stream profiles
    print("\n  Depth Stream Profiles:")
    try:
        sensor = _get_sensor_type(pipeline, "OB_SENSOR_DEPTH")
        profiles = pipeline.get_stream_profile_list(sensor)
        count = profiles.get_count()
        for i in range(count):
            p = profiles.get_stream_profile_by_index(i)
            if hasattr(p, "get_width"):
                print(f"    [{i:2d}] {p.get_width()}x{p.get_height()}  {p.get_format()}  {p.get_fps()}fps")
            else:
                print(f"    [{i:2d}] {p}")
    except Exception as e:
        print(f"    {e}")
    print()


def _get_sensor_type(pipeline, sensor_name):
    try:
        return getattr(pipeline, sensor_name)
    except AttributeError:
        if HAS_ORBBEC and OBSensorType is not None:
            sensor_map = {"OB_SENSOR_COLOR": "COLOR_SENSOR", "OB_SENSOR_DEPTH": "DEPTH_SENSOR"}
            mapped = sensor_map.get(sensor_name, sensor_name)
            return getattr(OBSensorType, mapped)
    raise RuntimeError(f"Could not access {sensor_name}")


def _get_default_profile(profile_list):
    try:
        if hasattr(profile_list, "get_default_video_stream_profile"):
            return profile_list.get_default_video_stream_profile()
        if hasattr(profile_list, "get_profile"):
            return profile_list.get_profile(0)
        if hasattr(profile_list, "__getitem__"):
            return profile_list[0]
    except Exception:
        pass
    raise RuntimeError("Cannot access stream profiles")


def _process_depth_frame(depth_frame, depth_scale):
    """Return depth in mm as float32. Invalid/out-of-range set to 0."""
    if depth_frame is None:
        return None
    try:
        w = depth_frame.get_width()
        h = depth_frame.get_height()
        raw = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
        depth_mm = raw.reshape((h, w)).astype(np.float32) * depth_scale * 1000.0
        # Valid range: 10mm–12m (relaxed from 20mm–10m for edge cases)
        invalid = (depth_mm < 10.0) | (depth_mm > 12000.0) | np.isnan(depth_mm)
        depth_mm[invalid] = 0.0
    except Exception:
        return None
    return depth_mm


def _process_color_frame(color_frame):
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


def capture_one_frame(output_path=None):
    """Capture one RGB frame from the Gemini camera and save it."""
    if not HAS_ORBBEC:
        print("Orbbec SDK not available. Install pyorbbecsdk for camera capture.")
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
        sensor_color = _get_sensor_type(pipeline, "OB_SENSOR_COLOR")
        profile_list = pipeline.get_stream_profile_list(sensor_color)
        color_profile = None
        if HAS_ORBBEC and hasattr(OBFormat, "RGB"):
            try:
                color_profile = profile_list.get_video_stream_profile(1280, 800, OBFormat.RGB, 30)
            except Exception:
                pass
        if color_profile is None:
            color_profile = _get_default_profile(profile_list)
        config.enable_stream(color_profile)
        pipeline.start(config)
        _print_camera_parameters(device, pipeline)
    except Exception as e:
        print(f"Camera error: {e}")
        return 1

    rgb = None
    for _ in range(30):
        frameset = pipeline.wait_for_frames(100)
        if frameset is None:
            continue
        cf = frameset.get_color_frame()
        if cf is not None:
            rgb = _process_color_frame(cf)
            if rgb is not None:
                break

    pipeline.stop()
    if rgb is None:
        print("Failed to capture RGB frame.")
        return 1

    if output_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("depth_graphs_capture")
        out_dir.mkdir(exist_ok=True)
        output_path = out_dir / f"capture_{ts}.jpg"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_path), rgb)
    print(f"Saved RGB: {output_path}  ({rgb.shape[1]}x{rgb.shape[0]})")
    return 0


def _get_valve_centers_from_rgb(rgb, yolo_model, ellipse_detector):
    """Run YOLO + ellipse on RGB, return list of (valve_id, ecx, ecy) for each valve."""
    results = yolo_model(rgb, conf=0.15, iou=0.7, max_det=15, verbose=False)
    raw_boxes = []
    if results[0].masks is not None:
        for i, box in enumerate(results[0].boxes):
            coords = box.xyxy[0].cpu().numpy()
            mask = results[0].masks.data[i].cpu().numpy()
            raw_boxes.append((coords[0], coords[1], coords[2], coords[3], float(box.conf[0]), mask))
    else:
        for box in results[0].boxes:
            coords = box.xyxy[0].cpu().numpy()
            raw_boxes.append((coords[0], coords[1], coords[2], coords[3], float(box.conf[0]), None))
    selected = filter_nested_boxes_and_select(raw_boxes)
    pad = ROI_PADDING_PX
    centers = []
    for valve_id, box_tuple in enumerate(selected):
        fx1, fy1, fx2, fy2, conf, mask = box_tuple
        ix1 = max(0, int(np.floor(fx1)) - pad)
        iy1 = max(0, int(np.floor(fy1)) - pad)
        ix2 = min(rgb.shape[1], int(np.ceil(fx2)) + pad)
        iy2 = min(rgb.shape[0], int(np.ceil(fy2)) + pad)
        rgb_roi = rgb[iy1:iy2, ix1:ix2].copy()
        if rgb_roi.size == 0:
            continue
        if mask is not None:
            mask_roi = mask[iy1:iy2, ix1:ix2]
            if mask_roi.size > 0:
                if mask_roi.shape[:2] != rgb_roi.shape[:2]:
                    mask_roi = cv2.resize(mask_roi, (rgb_roi.shape[1], rgb_roi.shape[0]),
                                          interpolation=cv2.INTER_NEAREST)
                mask_bin = (mask_roi > 0.5).astype(np.uint8)
                rgb_roi[mask_bin == 0] = 0
        ellipse_result, _ = ellipse_detector.detect(rgb_roi)
        if ellipse_result is not None:
            ecx_full = ellipse_result.center[0] + ix1
            ecy_full = ellipse_result.center[1] + iy1
        else:
            ecx_full = (fx1 + fx2) / 2.0
            ecy_full = (fy1 + fy2) / 2.0
        centers.append((valve_id, ecx_full, ecy_full))
    return centers


def _set_depth_work_mode_high_accuracy(device):
    """Set depth work mode to High Accuracy if available."""
    try:
        mode_list = device.get_depth_work_mode_list()
        count = mode_list.get_count()
        for i in range(count):
            m = mode_list.get_depth_work_mode_by_index(i)
            name = m.name if hasattr(m, "name") else str(m)
            if "high" in name.lower() and "accuracy" in name.lower():
                device.set_depth_work_mode(name)
                print(f"  Depth work mode set to: {name}")
                return True
        print("  'High Accuracy' mode not found, keeping default")
        return False
    except Exception as e:
        print(f"  Depth work mode set failed: {e}")
        return False


def capture_depth_variation(n_depth_frames=30, output_path=None, model_path=None, laser_strength=3, laser_energy_sweep=False):
    """
    1 RGB frame -> get valve centers (YOLO + ellipse) -> collect N depth frames ->
    sample depth at each center per frame -> plot depth vs frame index.

    When laser_energy_sweep=True: for each laser level 1-6, collect 60 depth frames; compute variance
    per valve per laser level; print which laser gives lowest variance for each valve.
    """
    if not HAS_ORBBEC:
        print("Orbbec SDK not available.")
        return 1

    if laser_energy_sweep:
        n_depth_frames = 60

    # Hardcoded: model dir = same directory as this script
    script_dir = Path(__file__).resolve().parent
    model_dir = script_dir
    model_p = Path(model_path) if model_path else (model_dir / "models" / "best.pt")
    if not model_p.exists():
        model_p = model_dir / "models" / "yolo26s_5valves_trained.pt"
    if not model_p.exists():
        model_p = model_dir / "yolo26s-seg.pt"
    if not model_p.exists():
        print("YOLO model not found. Use --model to specify path.")
        return 1

    yolo_model = YOLO(str(model_p))
    ellipse_detector = AdvancedEllipseDetector()

    print("Opening Gemini camera (color + depth)...")
    try:
        context = Context()
        devices = context.query_devices()
        if not devices:
            print("No Gemini camera found.")
            return 1
        device = devices[0]
        if laser_energy_sweep:
            _set_depth_work_mode_high_accuracy(device)
        pipeline = Pipeline(device)
        config = Config()
        target_w, target_h = 1280, 800

        sensor_color = _get_sensor_type(pipeline, "OB_SENSOR_COLOR")
        profile_list = pipeline.get_stream_profile_list(sensor_color)
        color_profile = None
        if HAS_ORBBEC and hasattr(OBFormat, "RGB"):
            try:
                color_profile = profile_list.get_video_stream_profile(target_w, target_h, OBFormat.RGB, 30)
            except Exception:
                pass
        if color_profile is None:
            color_profile = _get_default_profile(profile_list)
        config.enable_stream(color_profile)

        sensor_depth = _get_sensor_type(pipeline, "OB_SENSOR_DEPTH")
        depth_profile_list = pipeline.get_stream_profile_list(sensor_depth)
        depth_fmt = getattr(OBFormat, "Y16", None) if HAS_ORBBEC else None
        depth_profile = None
        if depth_fmt:
            try:
                depth_profile = depth_profile_list.get_video_stream_profile(target_w, target_h, depth_fmt, 30)
            except Exception:
                pass
        if depth_profile is None:
            depth_profile = _get_default_profile(depth_profile_list)
        config.enable_stream(depth_profile)

        if HAS_ORBBEC and OBAlignMode is not None:
            try:
                config.set_align_mode(OBAlignMode.SW_MODE)
            except Exception:
                pass

        try:
            pipeline.start(config)
        except (RuntimeError, OBError) as e:
            if "d2c" in str(e).lower() or "not support" in str(e).lower():
                config = Config()
                config.enable_stream(color_profile)
                config.enable_stream(depth_profile)
                pipeline.start(config)
            else:
                raise

        try:
            depth_scale = device.get_depth_scale()
            if depth_scale is None or depth_scale == 0:
                depth_scale = 0.001
        except Exception:
            depth_scale = 0.001

        # Laser control
        if HAS_ORBBEC and OBPropertyID is not None:
            try:
                device.set_bool_property(OBPropertyID.OB_PROP_LASER_BOOL, True)
                if not laser_energy_sweep:
                    device.set_int_property(OBPropertyID.OB_PROP_LASER_CONTROL_INT, laser_strength)
                    print(f"  Laser enabled, strength={laser_strength}")
                else:
                    print(f"  Laser enabled, will sweep OB_PROP_LASER_ENERGY_LEVEL_INT 1-6")
            except Exception as e:
                print(f"  Laser control failed: {e}")

        _print_camera_parameters(device, pipeline)
    except Exception as e:
        print(f"Camera error: {e}")
        return 1

    # Warm-up
    for _ in range(10):
        pipeline.wait_for_frames(100)

    # Step 1: Capture 1 RGB frame
    print("Capturing 1 RGB frame...")
    rgb = None
    for _ in range(50):
        fs = pipeline.wait_for_frames(100)
        if fs is None:
            continue
        cf = fs.get_color_frame()
        if cf is not None:
            rgb = _process_color_frame(cf)
            if rgb is not None:
                break
    if rgb is None:
        print("Failed to capture RGB.")
        pipeline.stop()
        return 1

    # Step 2: Get valve centers from RGB
    centers = _get_valve_centers_from_rgb(rgb, yolo_model, ellipse_detector)
    if not centers:
        print("No valves detected in RGB frame.")
        pipeline.stop()
        return 1
    n_found = len(centers)
    if n_found < NUM_VALVES:
        print(f"Found {n_found} valve(s) (expected up to {NUM_VALVES}) - processing detected valves only.")
    print(f"Valve centers: {[(v+1, round(cx,1), round(cy,1)) for v,cx,cy in centers]}")

    # Step 3: Collect depth frames
    depth_stack = []
    depth_series = {}  # valve_id -> [(frame_idx, d_mm), ...] or for sweep: valve_id -> laser_level -> [d_mm, ...]
    depth_series_by_laser = {}  # valve_id -> {laser_level: [d_mm, ...]} for sweep mode

    if laser_energy_sweep and HAS_ORBBEC and OBPropertyID is not None:
        energy_prop = getattr(OBPropertyID, "OB_PROP_LASER_ENERGY_LEVEL_INT", None)
        if energy_prop is not None:
            frames_per_level = 60
            print(f"Per laser level 1-6: collecting {frames_per_level} depth frames each...")
            for level in range(1, 7):
                try:
                    device.set_int_property(energy_prop, level)
                except Exception as e:
                    print(f"  Laser energy level {level} set failed: {e}")
                for _ in range(5):
                    pipeline.wait_for_frames(50)  # discard for setting to take effect
                level_frames = []
                collected = 0
                while collected < frames_per_level:
                    fs = pipeline.wait_for_frames(100)
                    if fs is None:
                        continue
                    df = fs.get_depth_frame()
                    if df is not None:
                        d = _process_depth_frame(df, depth_scale)
                        if d is not None:
                            if d.shape[:2] != rgb.shape[:2]:
                                d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                            level_frames.append(d)
                            collected += 1
                # Sample depth at each valve center for this laser level
                for valve_id, cx, cy in centers:
                    if valve_id not in depth_series_by_laser:
                        depth_series_by_laser[valve_id] = {}
                    depths = []
                    for depth_map in level_frames:
                        d_mm = depth_at_closest_valid_pixel(depth_map, cx, cy, half=15)
                        if d_mm > 0:
                            depths.append(d_mm)
                    depth_series_by_laser[valve_id][level] = depths
                print(f"  Laser {level}: collected {len(level_frames)} frames")
        else:
            laser_energy_sweep = False

    if not laser_energy_sweep:
        print(f"Collecting {n_depth_frames} depth frames...")
        for _ in range(n_depth_frames * 3 + 20):
            if len(depth_stack) >= n_depth_frames:
                break
            fs = pipeline.wait_for_frames(100)
            if fs is None:
                continue
            df = fs.get_depth_frame()
            if df is not None:
                d = _process_depth_frame(df, depth_scale)
                if d is not None:
                    if d.shape[:2] != rgb.shape[:2]:
                        d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                    depth_stack.append(d)

        pipeline.stop()
        if len(depth_stack) < 2:
            print(f"Only {len(depth_stack)} depth frames collected.")
            return 1
        print(f"Collected {len(depth_stack)} depth frames.")

        # Step 4: Sample depth at each center for each frame
        for valve_id, cx, cy in centers:
            depth_series[valve_id] = []
            for frame_idx, depth_map in enumerate(depth_stack):
                d_mm = depth_at_closest_valid_pixel(depth_map, cx, cy, half=15)
                if d_mm > 0:
                    depth_series[valve_id].append((frame_idx + 1, d_mm))
    else:
        pipeline.stop()
        if not depth_series_by_laser:
            print("No depth data collected.")
            return 1
        # Build depth_series for plotting (flatten: all frames in order for compatibility)
        for valve_id in depth_series_by_laser:
            all_pts = []
            frame_idx = 0
            for level in range(1, 7):
                depths = depth_series_by_laser[valve_id].get(level, [])
                for d_mm in depths:
                    frame_idx += 1
                    all_pts.append((frame_idx, d_mm))
            depth_series[valve_id] = all_pts

    valves_with_data = [v for v, pts in depth_series.items() if pts]
    if not valves_with_data:
        print("No valid depth samples at any valve center. Check depth data and valve positions.")
        if centers and depth_stack:
            v0, cx, cy = centers[0]
            dmap = depth_stack[0]
            roi = dmap[max(0, int(cy) - 60):int(cy) + 61, max(0, int(cx) - 60):int(cx) + 61]
            n_valid = int(np.sum(roi > 0))
            print(f"  Diagnostic: at valve center ({cx:.1f},{cy:.1f}), 121x121 px: {n_valid} valid depth pixels")
        return 1
    if len(valves_with_data) < len(depth_series):
        print(f"Valid depth at {len(valves_with_data)} valves (skipping {len(depth_series) - len(valves_with_data)} with no data).")

    # Print depth variance to terminal
    if laser_energy_sweep and depth_series_by_laser:
        print("\n--- Depth Variance by Laser Energy Level (60 samples per level per valve) ---")
        print("  For each valve: variance at each laser level 1-6. Lower = more stable.\n")
        valve_ids = sorted(v for v in depth_series_by_laser if any(depth_series_by_laser[v].get(l) for l in range(1, 7)))
        if not valve_ids:
            valve_ids = sorted(depth_series_by_laser.keys())
        # Build variance matrix: valve_id -> level -> (var, std, mean, median, t_mean, n)
        var_matrix = {}
        best_per_valve = {}
        for valve_id in valve_ids:
            by_level = depth_series_by_laser[valve_id]
            var_matrix[valve_id] = {}
            for level in range(1, 7):
                depths = by_level.get(level, [])
                if len(depths) > 1:
                    var_d = float(np.var(depths))
                    std_d = float(np.std(depths))
                    mean_d = float(np.mean(depths))
                    median_d = float(np.median(depths))
                    t_mean_d, t_fallback = _t_location(depths)
                    var_matrix[valve_id][level] = (var_d, std_d, mean_d, median_d, t_mean_d, t_fallback, len(depths))
                else:
                    median_d = float(np.median(depths)) if depths else 0.0
                    var_matrix[valve_id][level] = (float("inf"), 0.0, 0.0, median_d, median_d, True, len(depths))
            best_level = min(range(1, 7), key=lambda L: var_matrix[valve_id][L][0])
            best_per_valve[valve_id] = best_level
        # Print by valve: for each valve, show variance for each laser level
        for valve_id in valve_ids:
            print(f"  Valve {valve_id + 1}:")
            for level in range(1, 7):
                var_d, std_d, mean_d, median_d, t_mean_d, t_fallback, n = var_matrix[valve_id].get(level, (float("inf"), 0.0, 0.0, 0.0, 0.0, True, 0))
                best_marker = "  <-- best" if best_per_valve.get(valve_id) == level else ""
                t_label = f"t_mean={t_mean_d:.2f} mm (median fallback)" if t_fallback else f"t_mean={t_mean_d:.2f} mm"
                print(f"    Laser {level}: variance={var_d:.2f} mm², std={std_d:.2f} mm, mean={mean_d:.2f} mm, median={median_d:.2f} mm, {t_label} (n={n}){best_marker}")
            print()
        if best_per_valve:
            summary = ", ".join(f"V{v+1}=laser{lev}" for v, lev in sorted(best_per_valve.items()))
            print("  Best laser per valve (lowest variance): " + summary)
    else:
        print("\n--- Depth Variance ---")
        for valve_id in sorted(depth_series.keys()):
            pts = depth_series[valve_id]
            if not pts:
                continue
            y_vals = np.array([p[1] for p in pts])
            mean_d = float(np.mean(y_vals))
            median_d = float(np.median(y_vals))
            t_mean_d, t_fallback = _t_location(y_vals.tolist())
            var_d = float(np.var(y_vals)) if len(y_vals) > 1 else 0.0
            std_d = float(np.std(y_vals)) if len(y_vals) > 1 else 0.0
            t_label = f"t_mean={t_mean_d:.2f} mm (median fallback)" if t_fallback else f"t_mean={t_mean_d:.2f} mm"
            print(f"  Valve {valve_id + 1}: mean={mean_d:.2f} mm, median={median_d:.2f} mm, {t_label}, variance={var_d:.2f} mm², std={std_d:.2f} mm (n={len(y_vals)})")
        print()

    # Step 5: Plot - save each valve in its own folder
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"run_{ts}_laser_energy_sweep" if laser_energy_sweep else f"run_{ts}_laser{laser_strength}"
    if output_path is None:
        base_dir = Path("depth_graphs_capture") / run_name
    else:
        base_dir = Path(output_path) / run_name
    base_dir.mkdir(parents=True, exist_ok=True)

    colors = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6", "#f39c12"]
    for v_idx in sorted(depth_series.keys()):
        pts = depth_series[v_idx]
        if not pts:
            continue
        valve_folder = base_dir / f"valve_{v_idx + 1}"
        valve_folder.mkdir(exist_ok=True)
        x_vals = np.array([p[0] for p in pts])
        y_vals = np.array([p[1] for p in pts])
        mean_d = float(np.mean(y_vals))
        median_d = float(np.median(y_vals))
        std_d = float(np.std(y_vals)) if len(y_vals) > 1 else 0.0
        robust_mean_d = _compute_robust_mean(y_vals)
        color = colors[v_idx % len(colors)]

        if laser_energy_sweep and v_idx in depth_series_by_laser:
            # Bar chart: variance per laser level
            by_level = depth_series_by_laser[v_idx]
            levels = list(range(1, 7))
            vars_list = []
            stds_list = []
            for level in levels:
                depths = by_level.get(level, [])
                vars_list.append(float(np.var(depths)) if len(depths) > 1 else 0.0)
                stds_list.append(float(np.std(depths)) if len(depths) > 1 else 0.0)
            best_idx = np.argmin(vars_list)
            bar_colors = [color if i == best_idx else "lightgray" for i in range(len(levels))]
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.bar(levels, vars_list, color=bar_colors, edgecolor="black", linewidth=1)
            ax.set_xlabel("Laser energy level")
            ax.set_ylabel("Variance (mm²)")
            ax.set_title(f"V{v_idx + 1} - Depth variance by laser level (60 frames each, best=laser {levels[best_idx]})")
            ax.set_xticks(levels)
            ax.grid(True, alpha=0.3, axis="y")
            fig.tight_layout()
            plot_path = valve_folder / f"depth_variance_by_laser_{ts}.png"
            fig.savefig(str(plot_path), dpi=150)
            plt.close()
            print(f"Saved V{v_idx + 1}: {plot_path}  (best laser: {levels[best_idx]})")
        else:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(x_vals, y_vals, "o-", color=color, markersize=4, label="Depth")
            ax.axhline(mean_d, color="blue", linestyle="--", linewidth=1.5, label=f"Mean: {mean_d:.2f} mm")
            ax.axhline(median_d, color="orange", linestyle=":", linewidth=1.5, label=f"Median: {median_d:.2f} mm")
            ax.axhline(robust_mean_d, color="green", linestyle="-", linewidth=2, label=f"Robust mean: {robust_mean_d:.2f} mm")
            ax.fill_between(x_vals, mean_d - std_d, mean_d + std_d, alpha=0.2, color="gray", label=f"±1σ: {std_d:.2f} mm")
            ax.set_xlabel("Depth frame index")
            ax.set_ylabel("Depth at center (mm)")
            ax.set_title(f"V{v_idx + 1} - Depth variation ({len(depth_stack)} frames, laser={laser_strength})")
            ax.legend(loc="best", fontsize=9)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            plot_path = valve_folder / f"depth_variation_{ts}.png"
            fig.savefig(str(plot_path), dpi=150)
            plt.close()
            print(f"Saved V{v_idx + 1}: {plot_path}  (mean={mean_d:.2f}, median={median_d:.2f}, robust_mean={robust_mean_d:.2f}, std={std_d:.2f})")

    # Combined plot in base dir
    if laser_energy_sweep and depth_series_by_laser:
        # Bar chart: variance per valve per laser level (only valves with data)
        valve_ids = sorted(v for v in depth_series_by_laser if any(depth_series_by_laser[v].get(l) for l in range(1, 7)))
        if not valve_ids:
            valve_ids = sorted(depth_series_by_laser.keys())
        fig, ax = plt.subplots(figsize=(12, 6))
        n_valves = len(valve_ids)
        n_lasers = 6
        width = 0.12
        x_base = np.arange(n_valves) * (n_lasers * width + 0.5)
        for li, level in enumerate(range(1, 7)):
            vars_per_valve = []
            for v_idx in valve_ids:
                depths = depth_series_by_laser[v_idx].get(level, [])
                vars_per_valve.append(float(np.var(depths)) if len(depths) > 1 else 0.0)
            offset = (li - 2.5) * width
            ax.bar(x_base + offset, vars_per_valve, width, label=f"Laser {level}")
        ax.set_xlabel("Valve")
        ax.set_ylabel("Variance (mm²)")
        ax.set_title("Depth variance by valve and laser level (60 frames each)")
        ax.set_xticks(x_base)
        ax.set_xticklabels([f"V{v + 1}" for v in valve_ids])
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")
    else:
        fig, ax = plt.subplots(figsize=(10, 6))
        for v_idx in sorted(depth_series.keys()):
            pts = depth_series[v_idx]
            if not pts:
                continue
            x_vals = np.array([p[0] for p in pts])
            y_vals = np.array([p[1] for p in pts])
            mean_d = float(np.mean(y_vals))
            median_d = float(np.median(y_vals))
            std_d = float(np.std(y_vals)) if len(y_vals) > 1 else 0.0
            robust_mean_d = _compute_robust_mean(y_vals)
            color = colors[v_idx % len(colors)]
            ax.plot(x_vals, y_vals, "o-", color=color, markersize=4, label=f"V{v_idx + 1}")
            ax.axhline(mean_d, color=color, linestyle="--", linewidth=1, alpha=0.7)
            ax.axhline(robust_mean_d, color=color, linestyle="-", linewidth=1.5, alpha=0.9)
            ax.fill_between(x_vals, mean_d - std_d, mean_d + std_d, alpha=0.15, color=color)
        ax.set_xlabel("Depth frame index")
        ax.set_ylabel("Depth at center (mm)")
        ax.set_title(f"Depth variation ({len(depth_stack)} frames, laser={laser_strength}) - dashed=mean, solid=robust mean, shaded=±1σ")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    combined_path = base_dir / f"depth_variation_all_{ts}.png"
    fig.savefig(str(combined_path), dpi=150)
    plt.close()
    print(f"Saved combined: {combined_path}")

    # Save RGB with centers for reference
    rgb_vis = rgb.copy()
    for valve_id, cx, cy in centers:
        cv2.circle(rgb_vis, (int(cx), int(cy)), 8, (0, 255, 0), 2)
        cv2.putText(rgb_vis, f"V{valve_id+1}", (int(cx)-20, int(cy)-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    rgb_save = base_dir / f"rgb_centers_{ts}.jpg"
    cv2.imwrite(str(rgb_save), rgb_vis)
    print(f"Saved RGB with centers: {rgb_save}")

    return 0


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


def _t_location(depths):
    """Return (value, used_fallback). value = MLE location of Student's t, or median if fallback."""
    if not HAS_SCIPY or student_t is None or len(depths) < 2:
        val = float(np.median(depths)) if depths else 0.0
        return (val, True)
    try:
        arr = np.asarray(depths, dtype=np.float64)
        df, loc, scale = student_t.fit(arr)
        return (float(loc), False)
    except Exception:
        return (float(np.median(depths)), True)


def _compute_robust_mean(y_vals):
    """
    Remove invalid depth values, compute median and std, drop values >1 std from median,
    return mean of remaining values.
    """
    valid = np.array([v for v in y_vals if v > 0])
    if len(valid) == 0:
        return np.nan
    median_d = float(np.median(valid))
    std_d = float(np.std(valid)) if len(valid) > 1 else 0.0
    inlier_mask = np.abs(valid - median_d) <= std_d
    inliers = valid[inlier_mask]
    if len(inliers) == 0:
        return median_d
    return float(np.mean(inliers))


def depth_at_closest_valid_pixel(depth_map, cx, cy, half=15):
    """
    Return depth at the pixel whose center is closest to (cx, cy) and has valid depth (>0).
    Search within ±half neighborhood. Return 0 if no valid pixel found.
    """
    h, w = depth_map.shape
    center_ix = int(round(cx))
    center_iy = int(round(cy))
    best_d2 = float("inf")
    best_depth = 0.0
    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            iy = center_iy + dy
            ix = center_ix + dx
            if 0 <= iy < h and 0 <= ix < w:
                d_val = depth_map[iy, ix]
                if d_val > 0 and not np.isnan(d_val):
                    dist_sq = (ix + 0.5 - cx) ** 2 + (iy + 0.5 - cy) ** 2
                    if dist_sq < best_d2:
                        best_d2 = dist_sq
                        best_depth = float(d_val)
    return best_depth


def main():
    parser = argparse.ArgumentParser(description="Capture RGB frame or plot depth variation at valve centers")
    parser.add_argument("--capture-one", "-c", action="store_true",
                        help="Capture one RGB frame from camera and save it")
    parser.add_argument("--live-depth", "-l", action="store_true",
                        help="1 RGB -> valve centers -> N depth frames -> plot depth at each center")
    parser.add_argument("--depth-frames", "-d", type=int, default=30,
                        help="Number of depth frames to collect (default: 30, for --live-depth)")
    parser.add_argument("--laser-strength", "-L", type=int, default=3,
                        help="Laser strength (default: 3, try 0-80 depending on device)")
    parser.add_argument("--laser-energy-sweep", action="store_true",
                        help="High Accuracy mode, 60 frames with laser energy 1-6 (10 frames/level), print variance")
    parser.add_argument("--run-dir", "-r", type=str, default=None,
                        help="Path to run directory for depth graphs (e.g. test_04/run_20250117_123456_f30)")
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="YOLO model path (default: models/best.pt)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output path: for capture-one=image file; for live-depth/run-dir=plot PNG")
    args = parser.parse_args()

    if args.capture_one:
        return capture_one_frame(args.output)

    if args.live_depth:
        return capture_depth_variation(
            n_depth_frames=max(2, min(args.depth_frames, 200)),
            output_path=args.output,
            model_path=args.model,
            laser_strength=max(0, args.laser_strength),
            laser_energy_sweep=args.laser_energy_sweep,
        )

    if not args.run_dir:
        print("Use --capture-one, --live-depth, or --run-dir.")
        return 1

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        print(f"Run directory not found: {run_dir}")
        return 1

    captures_dir = run_dir / "captures"
    if not captures_dir.exists():
        print(f"Captures directory not found: {captures_dir}")
        return 1

    rgb_files = sorted(captures_dir.glob("capture_rgb_*.jpg"))
    if not rgb_files:
        print(f"No RGB captures found in {captures_dir}")
        return 1

    # Hardcoded: model dir = same directory as this script
    script_dir = Path(__file__).resolve().parent
    model_dir = script_dir
    model_path = Path(args.model) if args.model else (model_dir / "models" / "best.pt")
    if not model_path.exists():
        model_path = model_dir / "models" / "yolo26s_5valves_trained.pt"
    if not model_path.exists():
        model_path = model_dir / "yolo26s-seg.pt"
    if not model_path.exists():
        print(f"YOLO model not found. Use --model to specify path.")
        return 1

    yolo_model = YOLO(str(model_path))
    ellipse_detector = AdvancedEllipseDetector()

    # Collect depth at center per valve per capture
    depth_series = {}  # valve_idx -> [(capture_idx, depth_mm), ...]

    for cap_idx, rgb_path in enumerate(rgb_files):
        rgb = cv2.imread(str(rgb_path))
        if rgb is None:
            continue

        # Match depth file: capture_rgb_01_ts.jpg -> capture_depth_01_ts.npy
        suffix = rgb_path.stem.replace("capture_rgb_", "")
        depth_path = captures_dir / f"capture_depth_{suffix}.npy"
        if not depth_path.exists():
            continue

        depth = np.load(str(depth_path))
        if depth.shape[:2] != rgb.shape[:2]:
            depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

        results = yolo_model(rgb, conf=0.15, iou=0.7, max_det=15, verbose=False)
        raw_boxes = []
        if results[0].masks is not None:
            for i, box in enumerate(results[0].boxes):
                coords = box.xyxy[0].cpu().numpy()
                mask = results[0].masks.data[i].cpu().numpy()
                raw_boxes.append((coords[0], coords[1], coords[2], coords[3], float(box.conf[0]), mask))
        else:
            for box in results[0].boxes:
                coords = box.xyxy[0].cpu().numpy()
                raw_boxes.append((coords[0], coords[1], coords[2], coords[3], float(box.conf[0]), None))

        selected = filter_nested_boxes_and_select(raw_boxes)
        pad = ROI_PADDING_PX

        for valve_id, box_tuple in enumerate(selected):
            fx1, fy1, fx2, fy2, conf, mask = box_tuple
            ix1 = max(0, int(np.floor(fx1)) - pad)
            iy1 = max(0, int(np.floor(fy1)) - pad)
            ix2 = min(rgb.shape[1], int(np.ceil(fx2)) + pad)
            iy2 = min(rgb.shape[0], int(np.ceil(fy2)) + pad)
            rgb_roi = rgb[iy1:iy2, ix1:ix2].copy()
            if rgb_roi.size == 0:
                continue

            if mask is not None:
                mask_roi = mask[iy1:iy2, ix1:ix2]
                if mask_roi.size > 0:
                    if mask_roi.shape[:2] != rgb_roi.shape[:2]:
                        mask_roi = cv2.resize(mask_roi, (rgb_roi.shape[1], rgb_roi.shape[0]),
                                              interpolation=cv2.INTER_NEAREST)
                    mask_bin = (mask_roi > 0.5).astype(np.uint8)
                    rgb_roi[mask_bin == 0] = 0

            ellipse_result, _ = ellipse_detector.detect(rgb_roi)
            if ellipse_result is not None:
                ecx_roi, ecy_roi = ellipse_result.center
                ecx_full = ecx_roi + ix1
                ecy_full = ecy_roi + iy1
            else:
                ecx_full = (fx1 + fx2) / 2.0
                ecy_full = (fy1 + fy2) / 2.0

            d_mm = depth_at_closest_valid_pixel(depth, ecx_full, ecy_full, half=15)
            if d_mm <= 0:
                continue

            depth_series.setdefault(valve_id, []).append((cap_idx + 1, d_mm))

    if not depth_series:
        print("No depth data collected. Check run directory and model.")
        return 1
    n_valves = len([v for v, pts in depth_series.items() if pts])
    if n_valves < len(depth_series):
        print(f"Valid depth at {n_valves} valve(s) (some had no data).")
    print(f"Plotting depth variation for {n_valves} valve(s)...")

    # Plot (with mean, median, robust mean, std per valve)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6", "#f39c12"]
    for v_idx in sorted(depth_series.keys()):
        pts = depth_series[v_idx]
        if not pts:
            continue
        x_vals = np.array([p[0] for p in pts])
        y_vals = np.array([p[1] for p in pts])
        mean_d = float(np.mean(y_vals))
        median_d = float(np.median(y_vals))
        std_d = float(np.std(y_vals)) if len(y_vals) > 1 else 0.0
        robust_mean_d = _compute_robust_mean(y_vals)
        color = colors[v_idx % len(colors)]
        ax.plot(x_vals, y_vals, "o-", color=color, markersize=4, label=f"V{v_idx + 1} (μ={mean_d:.1f}, robust={robust_mean_d:.1f}, σ={std_d:.2f})")
        ax.axhline(mean_d, color=color, linestyle="--", linewidth=1, alpha=0.7)
        ax.axhline(robust_mean_d, color=color, linestyle="-", linewidth=1.5, alpha=0.9)
        ax.fill_between(x_vals, mean_d - std_d, mean_d + std_d, alpha=0.15, color=color)
    ax.set_xlabel("Capture index")
    ax.set_ylabel("Depth at center (mm)")
    ax.set_title("Depth variation - dashed=mean, solid=robust mean, shaded=±1σ")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = Path(args.output) if args.output else run_dir / "depth_variation.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close()
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

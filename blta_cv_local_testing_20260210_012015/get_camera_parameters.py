#!/usr/bin/env python3
"""Set depth work mode to High Accuracy, then print depth mode, laser control,
and depth stream profiles to verify."""

import sys
from pyorbbecsdk import Pipeline, Config, Context

try:
    from pyorbbecsdk import OBSensorType, OBFormat, OBPropertyID
    HAS_OB = True
except ImportError:
    HAS_OB = False
    OBSensorType = None
    OBFormat = None
    OBPropertyID = None


def main():
    context = Context()
    devices = context.query_devices()
    if not devices:
        print("No camera found")
        return 1

    device = devices[0]
    info = device.get_device_info()
    print(f"Device: {info.get_name()} (S/N: {info.get_serial_number()})")

    # Depth work mode
    print("\n--- Depth Work Mode ---")
    try:
        mode_list = device.get_depth_work_mode_list()
        count = mode_list.get_count()
        print(f"  Available modes ({count}):")
        for i in range(count):
            m = mode_list.get_depth_work_mode_by_index(i)
            print(f"    [{i}] {m}")
    except Exception as e:
        print(f"  Available modes error: {e}")
        mode_list = None

    try:
        current = device.get_depth_work_mode()
        print(f"  Current (before): {current}")
    except Exception as e:
        print(f"  Current: error ({e})")

    # Always set to High Accuracy
    if mode_list is not None:
        found = False
        count = mode_list.get_count()
        for i in range(count):
            m = mode_list.get_depth_work_mode_by_index(i)
            name = m.name if hasattr(m, 'name') else str(m)
            if "high" in name.lower() and "accuracy" in name.lower():
                device.set_depth_work_mode(name)
                new_mode = device.get_depth_work_mode()
                print(f"  Set to: {new_mode}")
                found = True
                break
        if not found:
            print("  'High Accuracy' mode not found in available modes")

    # Laser control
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

    # Depth stream profiles
    print("\n--- Depth Stream Profiles ---")
    pipeline = Pipeline(device)
    try:
        if HAS_OB and OBSensorType is not None:
            sensor = getattr(OBSensorType, 'DEPTH_SENSOR', None)
            if sensor is None:
                sensor = pipeline.OB_SENSOR_DEPTH
        else:
            sensor = pipeline.OB_SENSOR_DEPTH
        profiles = pipeline.get_stream_profile_list(sensor)
        count = profiles.get_count()
        for i in range(count):
            p = profiles.get_stream_profile_by_index(i)
            if hasattr(p, 'get_width'):
                print(f"  [{i:2d}] {p.get_width()}x{p.get_height()}  {p.get_format()}  {p.get_fps()}fps")
            else:
                print(f"  [{i:2d}] {p}")
    except Exception as e:
        print(f"  Error: {e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

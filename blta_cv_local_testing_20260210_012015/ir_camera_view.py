#!/usr/bin/env python3
"""
IR stream demo for Orbbec Gemini (e.g. 336L) using official SDK pattern.
- Preview: post-processed IR (GaussianBlur, equalizeHist, medianBlur) for better visibility.
- Press C or Space: capture current frame, show processed result, save to file.
- Press Q or ESC: quit.
"""

import cv2
import numpy as np
from datetime import datetime
from pathlib import Path

from pyorbbecsdk import Pipeline, Config

try:
    from pyorbbecsdk import OBSensorType, OBFrameType, OBFormat
except ImportError:
    OBSensorType = OBFrameType = OBFormat = None

ESC_KEY = 27
CAPTURE_KEYS = (ord("c"), ord("C"), ord(" "))


def process_ir_frame(ir_frame, is_dual_ir=False):
    """Official SDK-style IR frame processing. Returns BGR image or None."""
    if ir_frame is None:
        return None
    ir_frame = ir_frame.as_video_frame()
    ir_data = np.asanyarray(ir_frame.get_data())
    width = ir_frame.get_width()
    height = ir_frame.get_height()
    ir_format = ir_frame.get_format()

    if ir_format == OBFormat.Y8:
        ir_data = np.resize(ir_data, (height, width, 1))
        data_type = np.uint8
        image_dtype = cv2.CV_8UC1
        max_data = 255
    elif ir_format == OBFormat.MJPG:
        ir_data = cv2.imdecode(ir_data, cv2.IMREAD_UNCHANGED)
        data_type = np.uint8
        image_dtype = cv2.CV_8UC1
        max_data = 255
        if ir_data is None:
            print("decode mjpeg failed")
            return None
        ir_data = np.resize(ir_data, (height, width, 1))
    else:
        ir_data = np.frombuffer(ir_data, dtype=np.uint16)
        data_type = np.uint16
        image_dtype = cv2.CV_16UC1
        max_data = 65535
        ir_data = np.resize(ir_data, (height, width, 1))

    cv2.normalize(ir_data, ir_data, 0, max_data, cv2.NORM_MINMAX, dtype=image_dtype)
    ir_data = ir_data.astype(data_type)
    result = cv2.cvtColor(ir_data, cv2.COLOR_GRAY2BGR)

    if is_dual_ir:
        target_width, target_height = 640, 400
        aspect_ratio = width / height
        target_ratio = target_width / target_height
        if aspect_ratio > target_ratio:
            new_width = target_width
            new_height = int(target_width / aspect_ratio)
        else:
            new_height = target_height
            new_width = int(target_height * aspect_ratio)
        interpolation = cv2.INTER_AREA if (width > new_width or height > new_height) else cv2.INTER_CUBIC
        scaled = cv2.resize(result, (new_width, new_height), interpolation=interpolation)
        result = np.zeros((target_height, target_width, 3), dtype=np.uint8)
        x_offset = (target_width - new_width) // 2
        y_offset = (target_height - new_height) // 2
        result[y_offset : y_offset + new_height, x_offset : x_offset + new_width] = scaled

    return result


def enhance_ir(bgr_image):
    """Apply post-processing for better visibility: GaussianBlur, equalizeHist, medianBlur."""
    if bgr_image is None or bgr_image.size == 0:
        return None
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    ir = cv2.GaussianBlur(gray, (5, 5), 0)
    ir = cv2.equalizeHist(ir)
    ir = cv2.medianBlur(ir, 5)
    return cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)


def main():
    if OBSensorType is None or OBFrameType is None:
        print("pyorbbecsdk with OBSensorType, OBFrameType required.")
        return 1

    config = Config()
    pipeline = Pipeline()
    device = pipeline.get_device()
    sensor_list = device.get_sensor_list()

    has_dual_ir = False
    for i in range(len(sensor_list)):
        st = sensor_list[i].get_type()
        if st == OBSensorType.LEFT_IR_SENSOR or st == OBSensorType.RIGHT_IR_SENSOR:
            has_dual_ir = True
            break

    if has_dual_ir:
        config.enable_video_stream(OBSensorType.LEFT_IR_SENSOR)
        config.enable_video_stream(OBSensorType.RIGHT_IR_SENSOR)
        print("Dual IR (Left + Right) enabled.")
    else:
        config.enable_video_stream(OBSensorType.IR_SENSOR)
        print("Single IR enabled.")

    pipeline.start(config)

    out_dir = Path(__file__).resolve().parent.parent / "test_images"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Preview: post-processed IR. Press C or Space to capture, Q or ESC to quit.")

    try:
        while True:
            frames = pipeline.wait_for_frames(100)
            if frames is None:
                continue

            if has_dual_ir:
                left_ir = frames.get_frame(OBFrameType.LEFT_IR_FRAME)
                right_ir = frames.get_frame(OBFrameType.RIGHT_IR_FRAME)
                left_bgr = process_ir_frame(left_ir, True)
                right_bgr = process_ir_frame(right_ir, True)
                if left_bgr is None and right_bgr is None:
                    continue
                if left_bgr is not None and right_bgr is not None:
                    preview_bgr = np.hstack((left_bgr, right_bgr))
                else:
                    preview_bgr = left_bgr if left_bgr is not None else right_bgr
            else:
                ir_frame = frames.get_frame(OBFrameType.IR_FRAME)
                preview_bgr = process_ir_frame(ir_frame)

            if preview_bgr is None:
                continue

            # Post-processed preview (what you see live)
            enhanced = enhance_ir(preview_bgr)
            if enhanced is not None:
                cv2.imshow("IR Preview (processed)", enhanced)

            key = cv2.waitKey(1) & 0xFF
            if key in (ESC_KEY, ord("q"), ord("Q")):
                break
            if key in CAPTURE_KEYS:
                # Capture: same post-processing, show and save
                captured = enhance_ir(preview_bgr)
                if captured is not None:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    path = out_dir / f"ir_capture_{ts}.png"
                    cv2.imwrite(str(path), captured)
                    print(f"Saved: {path}")
                    cv2.imshow("Captured IR (processed)", captured)
                    # Keep captured window open until key
                    while True:
                        k = cv2.waitKey(100) & 0xFF
                        if k in (ESC_KEY, ord("q"), ord("Q"), ord("c"), ord("C"), ord(" ")):
                            break
                    try:
                        cv2.destroyWindow("Captured IR (processed)")
                    except cv2.error:
                        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3

import base64
import json
import time
import numpy as np
import cv2

def now_ms():
    return int(time.time() * 1000)

def bgr_to_jpeg_bytes(img_bgr, quality=80):
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return bytes(buf)

def jpeg_bytes_to_bgr(jpeg_bytes):
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)   
    if img is None:
        raise RuntimeError("cv2.imdecode failed")
    return img

def depth_to_bytes(depth_map):
    return depth_map.tobytes()

def bytes_to_depth(depth_bytes, shape, dtype=np.float32):
    return np.frombuffer(depth_bytes, dtype=dtype).reshape(shape)

def b64_encode(data):
    return base64.b64encode(data).decode("ascii")

def b64_decode(data_b64):
    return base64.b64decode(data_b64.encode("ascii"))

def make_zed_frame_msg(rgb_bgr, depth_m, fx, fy, cx, cy, frame_id=0, jpeg_quality=80):
    rgb_jpg = bgr_to_jpeg_bytes(rgb_bgr, quality=jpeg_quality)
    depth_bytes = depth_to_bytes(depth_m)
    
    return {
        "type": "zed_frame",
        "frame_id": int(frame_id),
        "client_ts_ms": now_ms(),
        "jpeg_quality": int(jpeg_quality),
        "rgb_jpeg_b64": b64_encode(rgb_jpg),
        "depth_b64": b64_encode(depth_bytes),
        "depth_shape": list(depth_m.shape),
        "depth_dtype": str(depth_m.dtype),
        "intrinsics": {
            "fx": float(fx),
            "fy": float(fy),
            "cx": float(cx),
            "cy": float(cy)
        }
    }

def parse_zed_frame_msg(msg):
    if msg.get("type") != "zed_frame":
        raise ValueError("Not a ZED frame message")
    
    frame_id = int(msg["frame_id"])
    client_ts_ms = int(msg.get("client_ts_ms", 0))
    
    rgb = jpeg_bytes_to_bgr(b64_decode(msg["rgb_jpeg_b64"]))
    
    depth_shape = tuple(msg["depth_shape"])
    depth_dtype = np.dtype(msg["depth_dtype"])
    depth_bytes = b64_decode(msg["depth_b64"])
    depth = bytes_to_depth(depth_bytes, depth_shape, depth_dtype)
    
    intrinsics = msg["intrinsics"]
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])
    
    return frame_id, client_ts_ms, rgb, depth, fx, fy, cx, cy

def make_result_msg(frame_id, client_ts_ms, ok, valves=None, error=None):
    return {
        "type": "result",
        "frame_id": int(frame_id),
        "client_ts_ms": int(client_ts_ms),
        "server_ts_ms": now_ms(),
        "ok": bool(ok),
        "valves": valves if valves else None,
        "error": str(error) if error else None
    }

def dumps_msg(msg):
    return json.dumps(msg, separators=(",", ":"))

def loads_msg(text):
    return json.loads(text)



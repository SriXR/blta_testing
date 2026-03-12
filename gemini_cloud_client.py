#!/usr/bin/env python3
"""
Gemini Cloud Client (WORKING VERSION)
Based on gemini_capture_working.py with cloud connectivity
Sends RGB and Depth to cloud server for valve detection
"""

import numpy as np
import cv2
import asyncio
import websockets
import sys
import time
import os
from pathlib import Path
from pyorbbecsdk import Pipeline, Config, Context

try:
    from pyorbbecsdk import OBSensorType, OBAlignMode, OBFormat
    HAS_OBSENSORTYPE = True
    HAS_OBALIGNMODE = True
    HAS_OBFORMAT = True
except ImportError:
    HAS_OBSENSORTYPE = False
    HAS_OBALIGNMODE = False
    HAS_OBFORMAT = False

sys.path.insert(0, str(Path(__file__).parent))
from zed_stream_protocol import make_zed_frame_msg, loads_msg, dumps_msg

# ==========================================================
# Helper Functions (from working capture code)
# ==========================================================

def get_default_profile(profile_list):
    """Get default profile with fallbacks"""
    try:
        if hasattr(profile_list, 'get_default_video_stream_profile'):
            return profile_list.get_default_video_stream_profile()
        elif hasattr(profile_list, 'get_profile'):
            return profile_list.get_profile(0)
        elif hasattr(profile_list, '__getitem__'):
            return profile_list[0]
        else:
            raise RuntimeError("Cannot access profiles")
    except Exception as e:
        raise RuntimeError(f"Failed to get default profile: {e}")

def get_frame_dimensions(frame):
    """Get frame dimensions with fallbacks"""
    try:
        if hasattr(frame, 'get_width') and hasattr(frame, 'get_height'):
            return frame.get_width(), frame.get_height()
        elif hasattr(frame, 'width') and hasattr(frame, 'height'):
            return frame.width, frame.height
        else:
            return None, None
    except:
        return None, None

def get_frame_format(frame):
    """Get frame format with fallbacks"""
    try:
        if hasattr(frame, 'get_format'):
            return frame.get_format()
        elif hasattr(frame, 'format'):
            return frame.format
        else:
            return None
    except:
        return None

def process_color_frame(color_frame):
    """Process color frame with format handling (from working code)"""
    if color_frame is None:
        return None
    
    width, height = get_frame_dimensions(color_frame)
    if width is None or height is None:
        return None
    
    # Get raw data
    color_data = np.asanyarray(color_frame.get_data())
    format_type = get_frame_format(color_frame)
    
    # Handle different formats
    if HAS_OBFORMAT and format_type == OBFormat.YUYV:
        # YUYV format - convert to BGR
        color_data = color_data.reshape((height, width, 2))
        color_data = cv2.cvtColor(color_data, cv2.COLOR_YUV2BGR_YUYV)
    elif HAS_OBFORMAT and format_type == OBFormat.MJPG:
        # MJPEG format - decode
        color_data = cv2.imdecode(color_data, cv2.IMREAD_COLOR)
    elif HAS_OBFORMAT and (format_type == OBFormat.RGB888 or format_type == OBFormat.BGR888):
        # RGB/BGR format
        color_data = color_data.reshape((height, width, 3))
        if format_type == OBFormat.RGB888:
            color_data = cv2.cvtColor(color_data, cv2.COLOR_RGB2BGR)
    else:
        # Try generic reshape - assume RGB
        try:
            total = color_data.size
            if total == width * height * 3:
                color_data = color_data.reshape((height, width, 3))
                color_data = cv2.cvtColor(color_data, cv2.COLOR_RGB2BGR)
            else:
                # Try to infer dimensions
                for w in [1920, 1280, 640]:
                    h = (total // 3) // w
                    if w * h * 3 == total and h > 0:
                        color_data = color_data.reshape((h, w, 3))
                        color_data = cv2.cvtColor(color_data, cv2.COLOR_RGB2BGR)
                        break
                else:
                    return None
        except Exception as e:
            print(f"⚠ Warning: Failed to process color frame: {e}")
            return None
    
    return color_data

def process_depth_frame_for_cloud(depth_frame, depth_scale=0.001):
    """Process depth frame for cloud - downsample and convert to meters"""
    if depth_frame is None:
        return None
    
    width, height = get_frame_dimensions(depth_frame)
    if width is None or height is None:
        return None
    
    # Get raw data
    depth_data = np.asanyarray(depth_frame.get_data())
    
    # Calculate expected size (uint16 = 2 bytes per pixel)
    expected_size = width * height * 2
    
    # Reshape based on actual data size
    if len(depth_data) == expected_size:
        depth_data = np.frombuffer(depth_data, dtype=np.uint16).reshape((height, width))
    else:
        # Try to infer correct dimensions
        total_pixels = len(depth_data) // 2
        # Try common resolutions
        for w in [640, 1280, 1920]:
            h = total_pixels // w
            if w * h == total_pixels and h > 0:
                depth_data = np.frombuffer(depth_data[:w*h*2], dtype=np.uint16).reshape((h, w))
                break
        else:
            # Use provided dimensions and truncate if needed
            depth_data = np.frombuffer(depth_data[:expected_size], dtype=np.uint16).reshape((height, width))
    
    # CRITICAL: Downsample to 640x480 to prevent memory issues
    depth_data = cv2.resize(depth_data.astype(np.uint16), (640, 480), interpolation=cv2.INTER_NEAREST)
    
    # Convert to float32 meters
    depth_m = depth_data.astype(np.float32) * depth_scale
    np.clip(depth_m, 0.0, 10.0, out=depth_m)
    
    return depth_m

def process_depth_frame_for_display(depth_frame):
    """Process depth frame for display visualization"""
    if depth_frame is None:
        return None
    
    width, height = get_frame_dimensions(depth_frame)
    if width is None or height is None:
        return None
    
    # Get raw data
    depth_data = np.asanyarray(depth_frame.get_data())
    
    # Calculate expected size (uint16 = 2 bytes per pixel)
    expected_size = width * height * 2
    
    # Reshape
    if len(depth_data) == expected_size:
        depth_data = np.frombuffer(depth_data, dtype=np.uint16).reshape((height, width))
    else:
        total_pixels = len(depth_data) // 2
        for w in [640, 1280, 1920]:
            h = total_pixels // w
            if w * h == total_pixels and h > 0:
                depth_data = np.frombuffer(depth_data[:w*h*2], dtype=np.uint16).reshape((h, w))
                break
        else:
            depth_data = np.frombuffer(depth_data[:expected_size], dtype=np.uint16).reshape((height, width))
    
    # Create colormap for visualization
    if depth_data.max() > 0:
        depth_display = cv2.normalize(depth_data, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        depth_colormap = cv2.applyColorMap(depth_display, cv2.COLORMAP_JET)
    else:
        depth_colormap = np.zeros((height, width, 3), dtype=np.uint8)
    
    return depth_colormap

# ==========================================================
# Cloud Client
# ==========================================================

class GeminiCloudClient:
    def __init__(self, server_uri, reconnect_delay=2.0):
        self.server_uri = server_uri
        self.reconnect_delay = reconnect_delay
        self.pipeline = None
        self.device = None
        self.fx = self.fy = self.cx = self.cy = None
        self.depth_scale = 0.001
        self.frame_id = 0

    def init_camera(self):
        """Initialize camera using working capture code logic"""
        context = Context()
        devices = context.query_devices()
        
        if not devices:
            raise RuntimeError("No Gemini camera found")
        
        self.device = devices[0]
        print(f"Found device: {self.device.get_device_info().get_name()}")
        
        pipeline = Pipeline(self.device)
        config = Config()
        
        # Enable Color stream (using SDK example pattern with default profiles)
        try:
            sensor_color = None
            try:
                sensor_color = pipeline.OB_SENSOR_COLOR
            except AttributeError:
                if HAS_OBSENSORTYPE:
                    sensor_color = OBSensorType.COLOR_SENSOR
            
            if sensor_color is None:
                raise RuntimeError("Could not determine color sensor type")
            
            profile_list = pipeline.get_stream_profile_list(sensor_color)
            
            # Use default profile (SDK example pattern - simpler and more reliable)
            # The SDK example shows: get_default_video_stream_profile() with try/except fallback
            try:
                if hasattr(profile_list, 'get_default_video_stream_profile'):
                    color_profile = profile_list.get_default_video_stream_profile()
                else:
                    color_profile = get_default_profile(profile_list)
                config.enable_stream(color_profile)
                width, height = get_frame_dimensions(color_profile)
                if width and height:
                    print(f"✓ Color: {width}x{height} (default profile)")
            except Exception as e:
                # Final fallback
                print(f"⚠ Using fallback profile selection: {e}")
                color_profile = get_default_profile(profile_list)
                config.enable_stream(color_profile)
                width, height = get_frame_dimensions(color_profile)
                if width and height:
                    print(f"✓ Color: {width}x{height}")
        except Exception as e:
            raise RuntimeError(f"Color stream error: {e}")
        
        # Enable Depth stream
        try:
            sensor_depth = None
            try:
                sensor_depth = pipeline.OB_SENSOR_DEPTH
            except AttributeError:
                if HAS_OBSENSORTYPE:
                    sensor_depth = OBSensorType.DEPTH_SENSOR
            
            if sensor_depth is None:
                raise RuntimeError("Could not determine depth sensor type")
            
            profile_list = pipeline.get_stream_profile_list(sensor_depth)
            depth_profile = get_default_profile(profile_list)
            config.enable_stream(depth_profile)
            width, height = get_frame_dimensions(depth_profile) if hasattr(depth_profile, 'get_width') else (None, None)
            if width and height:
                print(f"✓ Depth: {width}x{height}")
        except Exception as e:
            raise RuntimeError(f"Depth stream error: {e}")
        
        # Disable alignment
        try:
            if HAS_OBALIGNMODE:
                config.set_align_mode(OBAlignMode.DISABLE)
        except Exception as e:
            print(f"⚠ Warning: Could not set alignment mode: {e}")
        
        # Start pipeline
        pipeline.start(config)
        
        # Get intrinsics
        try:
            camera_param = pipeline.get_camera_param()
            rgb_intrinsic = camera_param.rgb_intrinsic
            self.fx = float(rgb_intrinsic.fx)
            self.fy = float(rgb_intrinsic.fy)
            self.cx = float(rgb_intrinsic.cx)
            self.cy = float(rgb_intrinsic.cy)
            print(f"✓ Intrinsics: fx={self.fx:.2f}, fy={self.fy:.2f}, cx={self.cx:.2f}, cy={self.cy:.2f}")
        except Exception as e:
            print(f"⚠ Warning: Could not get intrinsics: {e}, using defaults")
            self.fx = self.fy = 1200.0
            self.cx, self.cy = 960.0, 540.0
        
        # Get depth scale
        try:
            if hasattr(self.device, 'get_depth_scale'):
                self.depth_scale = self.device.get_depth_scale()
            elif hasattr(self.device, 'depth_scale'):
                self.depth_scale = self.device.depth_scale
            else:
                self.depth_scale = 0.001
        except Exception as e:
            print(f"⚠ Warning: Could not get depth scale: {e}, using 0.001")
            self.depth_scale = 0.001
        
        # Warm up
        print("Warming up camera...")
        for _ in range(10):
            pipeline.wait_for_frames(100)
        
        self.pipeline = pipeline
        print("✅ Camera initialized")
        return pipeline

    def capture_frame(self):
        """Capture RGB and depth frames"""
        if not self.pipeline:
            return None, None, None
        
        frames = self.pipeline.wait_for_frames(100)
        if not frames:
            return None, None, None
        
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        
        if not color_frame or not depth_frame:
            return None, None, None
        
        # Process frames using working code logic
        rgb_bgr = process_color_frame(color_frame)
        depth_m = process_depth_frame_for_cloud(depth_frame, self.depth_scale)
        depth_colormap = process_depth_frame_for_display(depth_frame)
        
        return rgb_bgr, depth_m, depth_colormap

    async def send_frame(self, ws, rgb, depth):
        """Send frame to server and receive result"""
        try:
            # Validate inputs
            if rgb is None:
                raise ValueError("RGB frame is None")
            if depth is None:
                raise ValueError("Depth frame is None")
            
            # Validate depth size before encoding
            if depth.size > 1_000_000:
                print(f"⚠ Warning: Depth array large ({depth.shape}, {depth.size} pixels), downsampling...")
                # Downsample depth to 640x480 if too large
                depth = cv2.resize(depth, (640, 480), interpolation=cv2.INTER_NEAREST)
                print(f"  Downsampled to: {depth.shape}")
            
            # Check message size before encoding
            print(f"📤 Preparing frame: RGB={rgb.shape}, Depth={depth.shape}")
            
            msg = make_zed_frame_msg(
                rgb, depth,
                self.fx, self.fy, self.cx, self.cy,
                frame_id=self.frame_id
            )
            self.frame_id += 1
            
            # Check message size
            msg_json = dumps_msg(msg)
            msg_size_mb = len(msg_json.encode('utf-8')) / (1024 * 1024)
            print(f"  Message size: {msg_size_mb:.2f} MB")
            
            if msg_size_mb > 45:  # Leave some margin below 50MB limit
                raise ValueError(f"Message too large: {msg_size_mb:.2f} MB (max 45 MB)")
            
            # Send message
            print(f"  Sending frame {self.frame_id - 1}...")
            await ws.send(msg_json)
            print(f"  ✓ Frame sent, waiting for response...")
            
            # Receive response with timeout
            resp = await asyncio.wait_for(ws.recv(), timeout=30)
            print(f"  ✓ Response received")
            
            return loads_msg(resp)
            
        except asyncio.TimeoutError:
            raise RuntimeError("Server did not respond within 30 seconds")
        except ValueError as e:
            raise ValueError(f"Frame validation error: {e}")
        except Exception as e:
            raise RuntimeError(f"Error sending frame: {type(e).__name__}: {e}")

    def display_results(self, rgb, result):
        """Display detection results"""
        vis = rgb.copy()
        
        if result.get("ok") and result.get("valves"):
            valves = result["valves"]
            print(f"\n{'='*60}")
            print(f"Frame {result.get('frame_id', '?')}: Detected {len(valves)} valve(s)")
            print(f"{'='*60}")
            
            # Prepare data for tabular display
            valve_data_table = []
            
            for valve in valves:
                valve_id = valve.get("valve_id", 0)
                bbox = valve.get("bbox", {})
                center_3d = valve.get("center_3d", {})
                tilt = valve.get("tilt", {})
                ellipse = valve.get("ellipse", {})
                
                x1, y1 = bbox.get("x1", 0), bbox.get("y1", 0)
                x2, y2 = bbox.get("x2", 0), bbox.get("y2", 0)
                
                # Draw bounding box
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw ellipse if available
                if ellipse and isinstance(ellipse, dict):
                    # Try to get image coordinates first (if server sends them), otherwise use ROI coordinates
                    ellipse_center_img = ellipse.get("center_image", None)
                    ellipse_center_roi = ellipse.get("center", [0, 0])
                    axes = ellipse.get("axes", [0, 0])
                    angle = ellipse.get("angle", 0)
                    confidence = ellipse.get("confidence", 0)
                    
                    print(f"  DEBUG: Ellipse data for valve {valve_id}:")
                    print(f"    Center (ROI): {ellipse_center_roi}")
                    if ellipse_center_img:
                        print(f"    Center (Image): {ellipse_center_img}")
                    print(f"    Axes: {axes}")
                    print(f"    Angle: {angle}°")
                    print(f"    Confidence: {confidence}%")
                    print(f"    Bbox: ({x1}, {y1}) to ({x2}, {y2})")
                    
                    # Determine center coordinates
                    cx_img = None
                    cy_img = None
                    
                    # Try to use image coordinates first (if server sends them)
                    if ellipse_center_img and isinstance(ellipse_center_img, (list, tuple)) and len(ellipse_center_img) >= 2:
                        try:
                            cx_img = int(float(ellipse_center_img[0]))
                            cy_img = int(float(ellipse_center_img[1]))
                            print(f"    Using image coordinates from server")
                        except (ValueError, TypeError) as e:
                            print(f"    ⚠ Error parsing image center: {e}, falling back to ROI coordinates")
                    
                    # Fall back to ROI coordinates + bbox offset
                    if cx_img is None or cy_img is None:
                        if isinstance(ellipse_center_roi, (list, tuple)) and len(ellipse_center_roi) >= 2:
                            try:
                                cx_img = int(float(ellipse_center_roi[0]) + x1)
                                cy_img = int(float(ellipse_center_roi[1]) + y1)
                                print(f"    Using ROI coordinates + bbox offset")
                            except (ValueError, TypeError) as e:
                                print(f"    ⚠ Error converting ROI center: {e}")
                        else:
                            print(f"    ⚠ Invalid ellipse center format: {ellipse_center_roi}")
                    
                    # Draw if we have valid coordinates
                    if cx_img is not None and cy_img is not None:
                        print(f"    Ellipse center (image): ({cx_img}, {cy_img})")
                        
                        # Ensure center is within image bounds
                        h, w = vis.shape[:2]
                        cx_img = max(0, min(cx_img, w - 1))
                        cy_img = max(0, min(cy_img, h - 1))
                        
                        # Draw ellipse center point (larger, more visible)
                        cv2.circle(vis, (cx_img, cy_img), 8, (0, 0, 255), -1)
                        cv2.circle(vis, (cx_img, cy_img), 8, (255, 255, 255), 2)
                        
                        # Draw ellipse (thicker, more visible)
                        if isinstance(axes, (list, tuple)) and len(axes) >= 2:
                            try:
                                axis_a = float(axes[0])
                                axis_b = float(axes[1])
                                
                                if axis_a > 0 and axis_b > 0:
                                    # cv2.ellipse expects (center, (width, height), angle, start_angle, end_angle, color, thickness)
                                    # axes[0] and axes[1] are already full axes (2*a, 2*b), so we use them directly
                                    semi_major = int(axis_a / 2)
                                    semi_minor = int(axis_b / 2)
                                    
                                    # Ensure reasonable size
                                    if semi_major > 5 and semi_minor > 5:
                                        # Draw ellipse with thin cyan outline for easy verification
                                        cv2.ellipse(vis,
                                                   (cx_img, cy_img),
                                                   (semi_major, semi_minor),  # Semi-axes
                                                   float(angle),
                                                   0, 360,
                                                   (0, 255, 255), 1)  # Cyan color, thin (1px)
                                        
                                        print(f"    ✓ Drawing ellipse: center=({cx_img}, {cy_img}), semi-axes=({semi_major}, {semi_minor}), angle={angle}°")
                                    else:
                                        print(f"    ⚠ Ellipse too small: semi-axes=({semi_major}, {semi_minor})")
                                else:
                                    print(f"    ⚠ Invalid axes values: ({axis_a}, {axis_b})")
                            except (ValueError, TypeError) as e:
                                print(f"    ⚠ Error parsing axes: {e}")
                        else:
                            print(f"    ⚠ Invalid axes format: {axes}")
                else:
                    print(f"  ⚠ No ellipse data for valve {valve_id} (ellipse={ellipse})")
                
                X = center_3d.get("x", 0)
                Y = center_3d.get("y", 0)
                Z = center_3d.get("z", 0)
                tilt_deg = tilt.get("total_deg", 0)
                
                cv2.putText(vis, f"V{valve_id}: ({X:.3f},{Y:.3f},{Z:.3f})", 
                           (x1, y1 - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(vis, f"Tilt: {tilt_deg:.1f}deg", 
                           (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                ellipse_conf = ellipse.get("confidence", 0) if ellipse else 0
                print(f"Valve {valve_id}: ({X:.4f}, {Y:.4f}, {Z:.4f}) m, Tilt: {tilt_deg:.2f}°, Ellipse Conf: {ellipse_conf:.2f}%")
                
                # Store data for tabular display
                valve_data_table.append({
                    'id': valve_id,
                    'X': X,
                    'Y': Y,
                    'Z': Z,
                    'tilt': tilt_deg,
                    'ellipse_conf': ellipse_conf
                })
            
            # Print tabular display
            if valve_data_table:
                print(f"\n{'='*80}")
                print(f"{'Valve Center Coordinates (3D)':^80}")
                print(f"{'='*80}")
                print(f"{'Valve':<8} {'X (m)':<12} {'Y (m)':<12} {'Z (m)':<12} {'Tilt (°)':<12} {'Ellipse Conf (%)':<15}")
                print(f"{'-'*80}")
                for v in sorted(valve_data_table, key=lambda x: x['id']):
                    print(f"V{v['id']:<7} {v['X']:>11.4f} {v['Y']:>11.4f} {v['Z']:>11.4f} {v['tilt']:>11.2f} {v['ellipse_conf']:>14.2f}")
                print(f"{'='*80}\n")
            
            print(f"{'='*60}\n")
        else:
            error = result.get("error", "Unknown error")
            print(f"❌ Error: {error}\n")
        
        return vis

    async def run(self):
        """Main loop with reconnection"""
        self.init_camera()
        
        while True:
            try:
                async with websockets.connect(
                    self.server_uri, 
                    max_size=50 * 1024 * 1024,
                    ping_interval=20,
                    ping_timeout=10
                ) as ws:
                    print("✅ Connected to server")
                    print("Press SPACE to capture and process, Q to quit\n")
                    
                    while True:
                        rgb, depth_m, depth_colormap = self.capture_frame()
                        
                        if rgb is None or depth_m is None:
                            await asyncio.sleep(0.1)
                            continue
                        
                        # Display fused view: RGB | Depth
                        target_size = (480, 360)
                        rgb_display = cv2.resize(rgb, target_size)
                        depth_display = cv2.resize(depth_colormap, target_size) if depth_colormap is not None else np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
                        
                        # Add labels
                        cv2.putText(rgb_display, 'RGB', (10, 25), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        cv2.putText(depth_display, 'Depth', (10, 25), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        
                        fused_view = np.hstack([rgb_display, depth_display])
                        cv2.imshow('Gemini Cloud Client (RGB | Depth)', fused_view)
                        
                        key = cv2.waitKey(1) & 0xFF
                        
                        if key == ord(' '):
                            print("\n📤 Capturing and sending frame...")
                            start_time = time.time()
                            
                            try:
                                result = await self.send_frame(ws, rgb, depth_m)
                                
                                elapsed = time.time() - start_time
                                print(f"✅ Frame sent and processed in {elapsed:.2f}s")
                                
                                if result.get("ok"):
                                    vis = self.display_results(rgb, result)
                                    # Show results in separate window
                                    vis_small = cv2.resize(vis, (1280, 720))
                                    cv2.imshow("Detection Results", vis_small)
                                    cv2.waitKey(0)
                                    cv2.destroyWindow("Detection Results")
                                else:
                                    error = result.get("error", "Unknown error")
                                    print(f"❌ Server error: {error}")
                                
                            except Exception as e:
                                print(f"❌ Error sending frame: {e}")
                                import traceback
                                traceback.print_exc()
                        
                        elif key == ord('q'):
                            print("\n👋 Quitting...")
                            return
                            
            except ConnectionRefusedError:
                print(f"⚠️  Connection refused. Retrying in {self.reconnect_delay}s...")
                await asyncio.sleep(self.reconnect_delay)
            except websockets.exceptions.ConnectionClosed:
                print("⚠️  Connection closed. Reconnecting...")
                await asyncio.sleep(self.reconnect_delay)
            except Exception as e:
                print(f"⚠️  Connection error: {e}. Retrying in {self.reconnect_delay}s...")
                await asyncio.sleep(self.reconnect_delay)
        
        # Cleanup
        if self.pipeline:
            self.pipeline.stop()
        cv2.destroyAllWindows()

# ==========================================================
# Main
# ==========================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="ws://44.222.61.47:8766",
                       help="Server WebSocket URL")
    args = parser.parse_args()
    
    client = GeminiCloudClient(args.server)
    
    try:
        asyncio.run(client.run())
    except KeyboardInterrupt:
        print("\n👋 Interrupted by user")
    except Exception as e:
        print(f"❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())


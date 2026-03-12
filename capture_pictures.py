#!/usr/bin/env python3
"""
Orbbec Gemini 336L Camera Capture Script (WORKING VERSION)
Captures RGB, Depth, and IR streams with proper format handling
Adapted to match current codebase style with robust fallbacks
"""

import numpy as np
import cv2
import json
import time
import os
from pathlib import Path
from datetime import datetime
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

def get_camera_parameters(pipeline):
    """Get intrinsic parameters directly from camera with fallbacks"""
    params = {
        'rgb': {},
        'depth': {},
        'ir': {}
    }
    
    try:
        # Get camera parameters from pipeline
        camera_param = pipeline.get_camera_param()
        
        # RGB Intrinsics
        rgb_intrinsic = camera_param.rgb_intrinsic
        params['rgb']['intrinsics'] = {
            'width': rgb_intrinsic.width,
            'height': rgb_intrinsic.height,
            'fx': rgb_intrinsic.fx,
            'fy': rgb_intrinsic.fy,
            'cx': rgb_intrinsic.cx,
            'cy': rgb_intrinsic.cy,
            'intrinsic_matrix': [
                [rgb_intrinsic.fx, 0.0, rgb_intrinsic.cx],
                [0.0, rgb_intrinsic.fy, rgb_intrinsic.cy],
                [0.0, 0.0, 1.0]
            ]
        }
        
        # RGB Distortion
        rgb_distortion = camera_param.rgb_distortion
        params['rgb']['distortion'] = {
            'k1': rgb_distortion.k1,
            'k2': rgb_distortion.k2,
            'k3': rgb_distortion.k3,
            'k4': rgb_distortion.k4,
            'k5': rgb_distortion.k5,
            'k6': rgb_distortion.k6,
            'p1': rgb_distortion.p1,
            'p2': rgb_distortion.p2,
            'coefficients': [
                rgb_distortion.k1, rgb_distortion.k2, 
                rgb_distortion.p1, rgb_distortion.p2, 
                rgb_distortion.k3
            ]
        }
        
        # Depth Intrinsics
        depth_intrinsic = camera_param.depth_intrinsic
        params['depth']['intrinsics'] = {
            'width': depth_intrinsic.width,
            'height': depth_intrinsic.height,
            'fx': depth_intrinsic.fx,
            'fy': depth_intrinsic.fy,
            'cx': depth_intrinsic.cx,
            'cy': depth_intrinsic.cy,
            'intrinsic_matrix': [
                [depth_intrinsic.fx, 0.0, depth_intrinsic.cx],
                [0.0, depth_intrinsic.fy, depth_intrinsic.cy],
                [0.0, 0.0, 1.0]
            ]
        }
        
        # Depth Distortion
        depth_distortion = camera_param.depth_distortion
        params['depth']['distortion'] = {
            'k1': depth_distortion.k1,
            'k2': depth_distortion.k2,
            'k3': depth_distortion.k3,
            'k4': depth_distortion.k4,
            'k5': depth_distortion.k5,
            'k6': depth_distortion.k6,
            'p1': depth_distortion.p1,
            'p2': depth_distortion.p2,
            'coefficients': [
                depth_distortion.k1, depth_distortion.k2, 
                depth_distortion.p1, depth_distortion.p2, 
                depth_distortion.k3
            ]
        }
        
        # IR Intrinsics (same as depth)
        params['ir']['intrinsics'] = params['depth']['intrinsics'].copy()
        params['ir']['distortion'] = params['depth']['distortion'].copy()
        
    except Exception as e:
        print(f"⚠ Warning: Could not get camera parameters: {e}")
        # Return empty params structure
        pass
    
    return params

def save_camera_parameters(params, filename="camera_parameters.json"):
    """Save camera parameters to JSON file"""
    with open(filename, 'w') as f:
        json.dump(params, f, indent=4)

def print_camera_info(params):
    """Print camera parameters in readable format"""
    print("\n" + "="*80)
    print("CAMERA INTRINSIC PARAMETERS")
    print("="*80)
    
    for stream in ['rgb', 'depth']:
        if stream in params and 'intrinsics' in params[stream]:
            intr = params[stream]['intrinsics']
            dist = params[stream]['distortion']
            print(f"\n{stream.upper()} INTRINSICS:")
            print(f"  Resolution: {intr['width']} x {intr['height']}")
            print(f"  fx={intr['fx']:.4f}, fy={intr['fy']:.4f}")
            print(f"  cx={intr['cx']:.4f}, cy={intr['cy']:.4f}")
            print(f"  k1={dist['k1']:.6f}, k2={dist['k2']:.6f}, k3={dist['k3']:.6f}")
            print(f"  p1={dist['p1']:.6f}, p2={dist['p2']:.6f}")
    
    print("="*80 + "\n")

def get_sensor_type(pipeline, sensor_name):
    """Get sensor type with fallbacks"""
    # Map common names to actual enum values
    sensor_map = {
        'OB_SENSOR_COLOR': 'COLOR_SENSOR',
        'OB_SENSOR_DEPTH': 'DEPTH_SENSOR',
        'OB_SENSOR_IR': 'IR_SENSOR',
    }
    
    # Try pipeline attribute first
    try:
        return getattr(pipeline, sensor_name)
    except AttributeError:
        pass
    
    # Try OBSensorType enum
    if HAS_OBSENSORTYPE:
        # Try direct name first
        try:
            return getattr(OBSensorType, sensor_name)
        except AttributeError:
            # Try mapped name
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
    """Process color frame with format handling"""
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

def process_depth_frame(depth_frame):
    """Process depth frame with proper reshaping"""
    if depth_frame is None:
        return None, None
    
    width, height = get_frame_dimensions(depth_frame)
    if width is None or height is None:
        return None, None
    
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
    
    # Create colormap for visualization
    if depth_data.max() > 0:
        depth_display = cv2.normalize(depth_data, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        depth_colormap = cv2.applyColorMap(depth_display, cv2.COLORMAP_JET)
    else:
        depth_colormap = np.zeros((height, width, 3), dtype=np.uint8)
    
    return depth_data, depth_colormap

def process_ir_frame(ir_frame):
    """Process IR frame with proper reshaping and enhanced visualization"""
    if ir_frame is None:
        return None, None
    
    try:
        width, height = get_frame_dimensions(ir_frame)
        if width is None or height is None:
            # Debug: print if we can't get dimensions
            if not hasattr(process_ir_frame, '_dim_warned'):
                print("⚠ IR frame: Could not get dimensions")
                process_ir_frame._dim_warned = True
            return None, None
        
        # Get raw data
        ir_data = np.asanyarray(ir_frame.get_data())
        
        # Calculate expected size (uint16 = 2 bytes per pixel)
        expected_size = width * height * 2
        
        # Reshape
        if len(ir_data) == expected_size:
            ir_data = np.frombuffer(ir_data, dtype=np.uint16).reshape((height, width))
        else:
            # Try to infer dimensions if size doesn't match
            total_pixels = len(ir_data) // 2
            for w in [640, 848, 1280, 1920]:
                h = total_pixels // w
                if w * h == total_pixels and h > 0:
                    ir_data = np.frombuffer(ir_data[:w*h*2], dtype=np.uint16).reshape((h, w))
                    if not hasattr(process_ir_frame, '_reshape_warned'):
                        print(f"⚠ IR frame: Reshaped from {width}x{height} to {w}x{h}")
                        process_ir_frame._reshape_warned = True
                    break
            else:
                ir_data = np.frombuffer(ir_data[:expected_size], dtype=np.uint16).reshape((height, width))
        
        # Enhanced normalization for better IR visualization
        if ir_data.max() > ir_data.min():
            # Apply adaptive histogram equalization for better contrast
            ir_8bit = cv2.normalize(ir_data, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            
            # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            ir_display = clahe.apply(ir_8bit)
            
            # Convert to 3-channel for display consistency
            ir_display = cv2.cvtColor(ir_display, cv2.COLOR_GRAY2BGR)
        else:
            ir_display = np.zeros((height, width, 3), dtype=np.uint8)
        
        return ir_data, ir_display
    except Exception as e:
        if not hasattr(process_ir_frame, '_error_warned'):
            print(f"⚠ IR frame processing error: {e}")
            import traceback
            traceback.print_exc()
            process_ir_frame._error_warned = True
        return None, None

def capture_orbbec_streams():
    """Capture RGB, Depth, and IR streams from Orbbec Gemini 336L"""
    
    # Initialize context and device (matching current codebase style)
    context = Context()
    devices = context.query_devices()
    
    if not devices:
        raise RuntimeError("No Gemini camera found")
    
    device = devices[0]
    print(f"Found device: {device.get_device_info().get_name()}")
    
    # Create pipeline
    pipeline = Pipeline(device)
    config = Config()
    
    # Enable Color stream with fallbacks
    try:
        # Try multiple methods to get sensor type (matching original working code)
        sensor_color = None
        try:
            sensor_color = pipeline.OB_SENSOR_COLOR
        except AttributeError:
            if HAS_OBSENSORTYPE:
                sensor_color = OBSensorType.COLOR_SENSOR
        
        if sensor_color is None:
            raise RuntimeError("Could not determine color sensor type")
        
        profile_list = pipeline.get_stream_profile_list(sensor_color)
        color_profile = get_default_profile(profile_list)
        config.enable_stream(color_profile)
        width, height = get_frame_dimensions(color_profile) if hasattr(color_profile, 'get_width') else (None, None)
        if width and height:
            print(f"✓ Color: {width}x{height}")
        else:
            print("✓ Color stream enabled")
    except Exception as e:
        print(f"⚠ Color stream error: {e}")
    
    # Enable Depth stream with fallbacks
    try:
        # Try multiple methods to get sensor type (matching original working code)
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
        else:
            print("✓ Depth stream enabled")
    except Exception as e:
        print(f"⚠ Depth stream error: {e}")
    
    # Enable IR stream with fallbacks
    ir_enabled = False
    try:
        # Try multiple methods to get sensor type (matching original working code)
        sensor_ir = None
        try:
            sensor_ir = pipeline.OB_SENSOR_IR
            print(f"  Found IR sensor via pipeline.OB_SENSOR_IR")
        except AttributeError:
            if HAS_OBSENSORTYPE:
                try:
                    sensor_ir = OBSensorType.IR_SENSOR
                    print(f"  Found IR sensor via OBSensorType.IR_SENSOR")
                except AttributeError:
                    print(f"  ⚠ OBSensorType.IR_SENSOR not found")
        
        if sensor_ir is None:
            print(f"  ⚠ Could not determine IR sensor type - IR stream will be disabled")
            print(f"  Note: Some Gemini models may not expose IR as a separate stream")
        else:
            try:
                profile_list = pipeline.get_stream_profile_list(sensor_ir)
                if profile_list is None:
                    print(f"  ⚠ IR profile list is None")
                else:
                    profile_count = 0
                    try:
                        if hasattr(profile_list, 'get_count'):
                            profile_count = profile_list.get_count()
                        elif hasattr(profile_list, '__len__'):
                            profile_count = len(profile_list)
                    except:
                        pass
                    
                    if profile_count == 0:
                        print(f"  ⚠ No IR profiles available (profile_count=0)")
                    else:
                        print(f"  Found {profile_count} IR profile(s)")
                        ir_profile = get_default_profile(profile_list)
                        config.enable_stream(ir_profile)
                        width, height = get_frame_dimensions(ir_profile) if hasattr(ir_profile, 'get_width') else (None, None)
                        if width and height:
                            print(f"✓ IR: {width}x{height}")
                        else:
                            print("✓ IR stream enabled")
                        ir_enabled = True
            except Exception as e:
                print(f"  ⚠ Failed to enable IR stream: {e}")
                import traceback
                traceback.print_exc()
    except Exception as e:
        print(f"⚠ IR stream error: {e}")
        import traceback
        traceback.print_exc()
    
    # Disable alignment with fallback
    try:
        if HAS_OBALIGNMODE:
            config.set_align_mode(OBAlignMode.DISABLE)
        else:
            # Try alternative method
            try:
                align_mode = getattr(pipeline, 'OB_ALIGN_DISABLE', None)
                if align_mode is not None:
                    config.set_align_mode(align_mode)
            except:
                pass
    except Exception as e:
        print(f"⚠ Warning: Could not set alignment mode: {e}")
    
    # Start pipeline
    pipeline.start(config)
    
    # Warm up
    print("Warming up camera...")
    for _ in range(10):
        pipeline.wait_for_frames(100)
    
    # Get and save camera parameters
    camera_params = get_camera_parameters(pipeline)
    save_camera_parameters(camera_params, "camera_parameters.json")
    print_camera_info(camera_params)
    
    print("Controls:")
    print("  SPACE - Capture")
    print("  Q     - Quit\n")
    
    capture_count = 0
    output_dir = Path(__file__).parent / "gemini_captures"
    output_dir.mkdir(exist_ok=True)
    print(f"Images will be saved to: {output_dir}\n")
    
    try:
        while True:
            # Wait for frames
            frames = pipeline.wait_for_frames(100)
            if frames is None:
                continue
            
            # Process frames
            color_data = process_color_frame(frames.get_color_frame())
            depth_data, depth_colormap = process_depth_frame(frames.get_depth_frame())
            
            # Debug IR frame
            ir_frame = frames.get_ir_frame()
            if ir_frame is None and not hasattr(capture_orbbec_streams, '_ir_none_warned'):
                print(f"⚠ IR frame is None - IR stream may not be available on this camera")
                print(f"   This is normal for some Gemini models that don't expose IR separately")
                print(f"   IR is used internally for depth calculation but not exposed as a separate stream")
                capture_orbbec_streams._ir_none_warned = True
            
            ir_data, ir_display = process_ir_frame(ir_frame)
            
            # Display frames - FUSED VIEW: RGB, Depth, and IR side-by-side
            display_images = []
            labels = []
            
            target_size = (480, 360)  # Smaller size to fit 3 views
            
            # RGB
            if color_data is not None:
                color_display = cv2.resize(color_data, target_size)
                display_images.append(color_display)
                labels.append('RGB')
            else:
                # Create placeholder
                placeholder = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
                cv2.putText(placeholder, 'No RGB', (target_size[0]//2 - 50, target_size[1]//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
                display_images.append(placeholder)
                labels.append('RGB (No Data)')
            
            # Depth
            if depth_colormap is not None:
                depth_display = cv2.resize(depth_colormap, target_size)
                display_images.append(depth_display)
                labels.append('Depth')
            else:
                # Create placeholder
                placeholder = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
                cv2.putText(placeholder, 'No Depth', (target_size[0]//2 - 60, target_size[1]//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
                display_images.append(placeholder)
                labels.append('Depth (No Data)')
            
            # IR
            if ir_display is not None:
                ir_display_resized = cv2.resize(ir_display, target_size)
                display_images.append(ir_display_resized)
                labels.append('IR')
            else:
                # Create placeholder
                placeholder = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
                cv2.putText(placeholder, 'No IR', (target_size[0]//2 - 40, target_size[1]//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
                display_images.append(placeholder)
                labels.append('IR (No Data)')
            
            # Add labels to images
            labeled_images = []
            for img, label in zip(display_images, labels):
                img_labeled = img.copy()
                # Add black background for text
                cv2.rectangle(img_labeled, (0, 0), (target_size[0], 35), (0, 0, 0), -1)
                cv2.putText(img_labeled, label, (10, 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                labeled_images.append(img_labeled)
            
            # Stack horizontally
            fused_view = np.hstack(labeled_images)
            cv2.imshow('RGB | Depth | IR', fused_view)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # Space key
                print("\n📸 SPACE BAR DETECTED - Capturing frames...")
                # Capture fresh frames for saving
                capture_frames = pipeline.wait_for_frames(100)
                if capture_frames is None:
                    print("  ❌ Failed to capture frames - frames is None")
                    continue
                
                print(f"  ✓ Frames captured successfully")
                
                # Process fresh frames
                print("  Step 2: Processing frames...")
                capture_color = process_color_frame(capture_frames.get_color_frame())
                capture_depth, capture_depth_colormap = process_depth_frame(capture_frames.get_depth_frame())
                capture_ir, capture_ir_display = process_ir_frame(capture_frames.get_ir_frame())
                
                print(f"    RGB: {'✓' if capture_color is not None else '✗'}")
                print(f"    Depth: {'✓' if capture_depth is not None else '✗'}")
                print(f"    IR: {'✓' if capture_ir is not None else '✗'}")
                
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                capture_count += 1
                
                print(f"\n  Step 3: Saving files...")
                print(f"  [Capture {capture_count}] {timestamp}")
                print(f"  Output directory: {output_dir}")
                saved_count = 0
                
                # Save RGB
                if capture_color is not None:
                    rgb_filename = output_dir / f"rgb_{timestamp}.png"
                    if cv2.imwrite(str(rgb_filename), capture_color):
                        print(f"  ✓ Saved: {rgb_filename.name}")
                        saved_count += 1
                    else:
                        print(f"  ✗ Failed to save RGB")
                else:
                    print(f"  ⚠ No RGB data to save")
                
                # Save Depth (visualization + raw data)
                if capture_depth is not None:
                    depth_filename = output_dir / f"depth_{timestamp}.png"
                    depth_raw_filename = output_dir / f"depth_raw_{timestamp}.npy"
                    if cv2.imwrite(str(depth_filename), capture_depth_colormap):
                        print(f"  ✓ Saved: {depth_filename.name}")
                        saved_count += 1
                    else:
                        print(f"  ✗ Failed to save depth visualization")
                    try:
                        np.save(str(depth_raw_filename), capture_depth)
                        print(f"  ✓ Saved: {depth_raw_filename.name}")
                        saved_count += 1
                    except Exception as e:
                        print(f"  ✗ Failed to save depth raw: {e}")
                else:
                    print(f"  ⚠ No depth data to save")
                
                # Save IR (visualization + raw data)
                if capture_ir is not None:
                    ir_filename = output_dir / f"ir_{timestamp}.png"
                    ir_raw_filename = output_dir / f"ir_raw_{timestamp}.npy"
                    if cv2.imwrite(str(ir_filename), capture_ir_display):
                        print(f"  ✓ Saved: {ir_filename.name}")
                        saved_count += 1
                    else:
                        print(f"  ✗ Failed to save IR visualization")
                    try:
                        np.save(str(ir_raw_filename), capture_ir)
                        print(f"  ✓ Saved: {ir_raw_filename.name}")
                        saved_count += 1
                    except Exception as e:
                        print(f"  ✗ Failed to save IR raw: {e}")
                else:
                    print(f"  ⚠ No IR data to save")
                
                # Save camera parameters
                try:
                    capture_params_filename = output_dir / f"params_{timestamp}.json"
                    save_camera_parameters(camera_params, str(capture_params_filename))
                    print(f"  ✓ Saved: {capture_params_filename.name}")
                    saved_count += 1
                except Exception as e:
                    print(f"  ✗ Failed to save parameters: {e}")
                
                print(f"✅ Capture complete: {saved_count} files saved\n")
                
            elif key == ord('q'):  # Q key
                print("\nQuitting...")
                break
    
    except KeyboardInterrupt:
        print("\n👋 Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        if pipeline:
            pipeline.stop()
        cv2.destroyAllWindows()
        print(f"\n✅ Total captures: {capture_count}")
        

if __name__ == "__main__":
    capture_orbbec_streams()

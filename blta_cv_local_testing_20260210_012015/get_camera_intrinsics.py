from pyorbbecsdk import *

pipeline = Pipeline()

# Color (RGB) intrinsics
profile_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
color_profile = profile_list.get_default_video_stream_profile()
color_intrinsics = color_profile.get_intrinsic()
print("RGB:", color_intrinsics.fx, color_intrinsics.fy, color_intrinsics.cx, color_intrinsics.cy)

# Depth intrinsics
profile_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
depth_profile = profile_list.get_default_video_stream_profile()
depth_intrinsics = depth_profile.get_intrinsic()
print("Depth:", depth_intrinsics.fx, depth_intrinsics.fy, depth_intrinsics.cx, depth_intrinsics.cy)
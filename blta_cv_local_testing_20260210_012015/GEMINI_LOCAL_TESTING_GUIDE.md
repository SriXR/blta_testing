# Gemini Local Testing Guide

## Overview
This script captures 10 images from the Orbbec Gemini 336L camera, detects valves using YOLO11s, finds precise centers using Advanced Ellipse Detector, calculates 3D position and tilt, and applies Kalman filtering for smooth, accurate results.

## Folder Structure

```
blta_cv/
├── scripts/
│   ├── gemini_local_testing.py          # Main script (THIS FILE)
│   ├── advanced_ellipse_detector.py     # Ellipse detection algorithm
│   └── valve_kalman_filter.py            # Kalman filter implementation
│
├── models/
│   └── yolo11s_5valves_trained.pt       # ✅ Trained YOLO model (19MB) - INCLUDED
│
├── gemini_local_testing/                 # Output directory (created automatically)
│   ├── captures/                         # Raw captured images
│   │   ├── capture_01_rgb_*.jpg         # RGB images
│   │   └── capture_01_depth_*.npy       # Depth maps (NumPy arrays)
│   └── results_kalman_filtered.csv      # Final results table
│
├── yolo11s.pt                            # Fallback pretrained model (if trained model missing)
│
└── venv/                                 # Python virtual environment (if using)
```

## Prerequisites

### 1. Python Dependencies
```bash
# Activate virtual environment (if using)
source venv/bin/activate

# Install required packages
pip install opencv-python numpy pandas ultralytics pyorbbecsdk
```

### GPU vs CPU
- **✅ Works on CPU**: The script will automatically use CPU if no GPU is available
- **Performance**: 
  - GPU: ~0.1-0.3 seconds per image
  - CPU: ~1-3 seconds per image
- **No changes needed**: YOLO (ultralytics) automatically detects and uses available hardware
- **All other components** (ellipse detector, Kalman filter, depth processing) run on CPU regardless

### 2. Camera Setup
- **Orbbec Gemini 336L** camera connected via USB
- Camera drivers installed
- Camera permissions granted

### 3. Model Files
- ✅ **Trained model included**: `models/yolo11s_5valves_trained.pt` (19MB)
- Fallback: `yolo11s.pt` (will be downloaded automatically by ultralytics if missing)

## How to Run

### Step 1: Navigate to Project Directory
```bash
cd /home/rove/Documents/blta_cv
```

### Step 2: Activate Virtual Environment (if using)
```bash
source venv/bin/activate
```

### Step 3: Run the Script
```bash
python3 scripts/gemini_local_testing.py
```

### Step 4: Wait for Processing
The script will:
1. Initialize camera
2. Load YOLO model
3. Initialize ellipse detector
4. Capture 10 images automatically
5. Process each image (detect valves, find centers, calculate 3D position & tilt)
6. Apply Kalman filtering across all 10 captures
7. Display results table
8. Save results to CSV

## Output

### Console Output
The script prints:
- Camera initialization status
- Model loading status
- Progress for each capture (1-10)
- Detection results for each valve
- Final Kalman-filtered results table
- Summary statistics

### Files Created
1. **`gemini_local_testing/captures/`**
   - `capture_01_rgb_YYYYMMDD_HHMMSS_mmm.jpg` - RGB images
   - `capture_01_depth_YYYYMMDD_HHMMSS_mmm.npy` - Depth maps

2. **`gemini_local_testing/results_kalman_filtered.csv`**
   - Tabular results with columns:
     - `Valve`: Valve number (1, 2, 3, ...)
     - `Frames`: Number of captures used for filtering
     - `Method`: "Kalman Filter" or "Raw (insufficient data)"
     - `Center_X_px`, `Center_Y_px`: Pixel coordinates
     - `X_m`, `Y_m`, `Z_m`: 3D position in meters
     - `Tilt_deg`, `Tilt_X_deg`, `Tilt_Y_deg`: Tilt angles
     - `Ellipse_Conf`: Ellipse detection confidence

## Example Output Table

```
   Valve  Frames        Method  Center_X_px  Center_Y_px     X_m     Y_m     Z_m  Tilt_deg  Tilt_X_deg  Tilt_Y_deg  Ellipse_Conf
0      1      10  Kalman Filter       450.2       320.5  0.0123  0.0045   0.5234     12.3       -2.1         5.4         85.2
1      2      10  Kalman Filter       680.1       315.8  0.0145  0.0032   0.5210     11.8       -1.9         5.1         82.5
2      3       8  Kalman Filter       890.3       318.2  0.0167  0.0041   0.5245     13.1       -2.3         5.8         88.1
```

## Troubleshooting

### Camera Not Found
```
❌ No Gemini camera found
```
**Solution**: 
- Check USB connection
- Verify camera is powered on
- Check permissions: `lsusb` should show Orbbec device

### Model Not Found
```
⚠️  Trained model not found, using pretrained YOLO11s
```
**Solution**: 
- Script will use pretrained model (less accurate for valves)
- To use trained model: Ensure `models/yolo11s_5valves_trained.pt` exists

### Import Errors
```
ModuleNotFoundError: No module named 'pyorbbecsdk'
```
**Solution**:
```bash
pip install pyorbbecsdk
# Or install from Orbbec SDK package
```

### No Valves Detected
```
⚠️  No valves detected, skipping...
```
**Solution**:
- Ensure valves are visible in camera view
- Check lighting conditions
- Verify YOLO confidence threshold (currently 0.25)

## Script Parameters

### YOLO Detection
- **Confidence threshold**: 0.25 (can be modified in script line 369)
- **IOU threshold**: 0.7
- **Max detections**: 10

### Kalman Filter
- **Process noise**: 0.01 (low - valves don't move much)
- **Measurement noise**: 0.1 (sensor uncertainty)
- **Initial uncertainty**: 1.0

### Camera Settings
- **Color stream**: RGB888 format
- **Depth stream**: 16-bit depth map
- **Alignment**: D2C (Depth-to-Color) software mode

## Key Features

1. **Automatic Capture**: Captures 10 images sequentially
2. **YOLO Detection**: Uses trained YOLO11s model for valve detection
3. **Precise Center Detection**: Advanced Ellipse Detector with 7-step pipeline
4. **3D Position**: Calculates X, Y, Z from depth map using pinhole camera model
5. **Tilt Calculation**: Computes tilt angles from plane fitting
6. **Kalman Filtering**: Smooths results across 10 captures for accuracy
7. **Tabular Output**: Clean, formatted results table
8. **CSV Export**: Results saved for further analysis

## Notes

- The script runs automatically - no user interaction required
- Each capture takes ~1-2 seconds to process
- Total runtime: ~30-60 seconds for 10 captures
- Results are Kalman-filtered for best accuracy
- If a valve is detected in fewer than 2 captures, raw measurement is used (no filtering)


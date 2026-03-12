#!/usr/bin/env python3
"""
Kalman Filter for Valve State Tracking

Tracks valve position, tilt, and ellipse parameters using Kalman filtering
for smooth, accurate state estimation from noisy measurements.
"""

import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ValveState:
    """Valve state vector"""
    center_3d: np.ndarray  # [X, Y, Z]
    tilt_total: float      # Total tilt angle (degrees)
    tilt_x: float          # X-axis tilt (degrees)
    tilt_y: float          # Y-axis tilt (degrees)
    normal: np.ndarray     # Normal vector [nx, ny, nz]
    ellipse_center: np.ndarray  # [cx, cy] in ROI
    ellipse_axes: np.ndarray    # [a, b] (semi-axes)
    ellipse_angle: float        # Rotation angle (degrees)
    ellipse_confidence: float   # Detection confidence


class ValveKalmanFilter:
    """
    Kalman filter for tracking a single valve's state.
    
    State vector: [X, Y, Z, tilt_total, tilt_x, tilt_y, nx, ny, nz, cx, cy, a, b, angle]
    - 3D position: X, Y, Z (meters)
    - Tilt angles: tilt_total, tilt_x, tilt_y (degrees)
    - Normal vector: nx, ny, nz (unit vector)
    - Ellipse: cx, cy (pixels), a, b (semi-axes), angle (degrees)
    """
    
    def __init__(self, 
                 process_noise: float = 0.01,
                 measurement_noise: float = 0.1,
                 initial_uncertainty: float = 1.0):
        """
        Initialize Kalman filter
        
        Args:
            process_noise: Process noise covariance (how much state can change)
            measurement_noise: Measurement noise covariance (sensor uncertainty)
            initial_uncertainty: Initial state uncertainty
        """
        # State vector size: 14 dimensions
        # [X, Y, Z, tilt_total, tilt_x, tilt_y, nx, ny, nz, cx, cy, a, b, angle]
        self.state_dim = 14
        
        # State vector
        self.x = np.zeros(self.state_dim, dtype=np.float64)
        
        # Covariance matrix (uncertainty in state estimate)
        self.P = np.eye(self.state_dim, dtype=np.float64) * initial_uncertainty
        
        # Process noise covariance (Q)
        self.Q = np.eye(self.state_dim, dtype=np.float64) * process_noise
        
        # Measurement noise covariance (R)
        self.R = np.eye(self.state_dim, dtype=np.float64) * measurement_noise
        
        # State transition matrix (F) - assume constant position model (identity)
        self.F = np.eye(self.state_dim, dtype=np.float64)
        
        # Measurement matrix (H) - we observe all states directly
        self.H = np.eye(self.state_dim, dtype=np.float64)
        
        # Track if initialized
        self.initialized = False

        # Number of successful update() calls (used for outlier gating warm-up)
        self.update_count = 0
    
    def initialize(self, measurement: Dict) -> None:
        """Initialize filter with first measurement"""
        center_3d = np.array([
            measurement["center_3d"]["x"],
            measurement["center_3d"]["y"],
            measurement["center_3d"]["z"]
        ])
        
        tilt_total = measurement["tilt"]["total_deg"]
        tilt_x = measurement["tilt"]["x_deg"]
        tilt_y = measurement["tilt"]["y_deg"]
        
        normal = np.array([
            measurement["normal"]["x"],
            measurement["normal"]["y"],
            measurement["normal"]["z"]
        ])
        
        ellipse_center = np.array(measurement["ellipse"]["center"])
        ellipse_axes = np.array(measurement["ellipse"]["axes"])
        ellipse_angle = measurement["ellipse"]["angle"]
        
        # Initialize state vector
        self.x = np.array([
            center_3d[0],      # X
            center_3d[1],      # Y
            center_3d[2],      # Z
            tilt_total,        # tilt_total
            tilt_x,            # tilt_x
            tilt_y,            # tilt_y
            normal[0],         # nx
            normal[1],         # ny
            normal[2],         # nz
            ellipse_center[0], # cx
            ellipse_center[1], # cy
            ellipse_axes[0],   # a
            ellipse_axes[1],   # b
            ellipse_angle      # angle
        ], dtype=np.float64)
        
        # Normalize normal vector
        normal_norm = np.linalg.norm(self.x[6:9])
        if normal_norm > 1e-6:
            self.x[6:9] = self.x[6:9] / normal_norm

        self.initialized = True
        self.update_count = 1
    
    def predict(self) -> None:
        """Predict next state (time update)"""
        if not self.initialized:
            return
        
        # State prediction: x = F * x
        self.x = self.F @ self.x
        
        # Covariance prediction: P = F * P * F^T + Q
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        # Normalize normal vector (ensure it remains unit vector)
        normal_norm = np.linalg.norm(self.x[6:9])
        if normal_norm > 1e-6:
            self.x[6:9] = self.x[6:9] / normal_norm
    
    def update(self, measurement: Dict) -> None:
        """Update filter with new measurement (measurement update)"""
        if not self.initialized:
            self.initialize(measurement)
            return
        
        # Save predicted state before update for outlier gating
        x_pred = self.x.copy()

        # Extract ellipse confidence (YOLO box confidence propagated in measurement)
        ellipse_conf = float(measurement.get("ellipse", {}).get("confidence", 0.0))
        # Normalize if accidentally in 0–100 range
        if ellipse_conf > 1.0:
            ellipse_conf = ellipse_conf / 100.0
        ellipse_conf = float(np.clip(ellipse_conf, 0.0, 1.0))
        
        # Extract measurement vector (camera-frame state)
        z = np.array([
            measurement["center_3d"]["x"],
            measurement["center_3d"]["y"],
            measurement["center_3d"]["z"],
            measurement["tilt"]["total_deg"],
            measurement["tilt"]["x_deg"],
            measurement["tilt"]["y_deg"],
            measurement["normal"]["x"],
            measurement["normal"]["y"],
            measurement["normal"]["z"],
            measurement["ellipse"]["center"][0],
            measurement["ellipse"]["center"][1],
            measurement["ellipse"]["axes"][0],
            measurement["ellipse"]["axes"][1],
            measurement["ellipse"]["angle"]
        ], dtype=np.float64)
        
        # Normalize normal vector in measurement
        normal_meas = z[6:9]
        normal_norm = np.linalg.norm(normal_meas)
        if normal_norm > 1e-6:
            z[6:9] = normal_meas / normal_norm

        # ----- Outlier gating (position + tilt jumps) -----
        is_outlier = False
        if self.update_count >= 2:
            # Position difference in metres
            pos_diff = float(np.linalg.norm(z[0:3] - x_pred[0:3]))
            # Total tilt difference in degrees
            tilt_diff = float(abs(z[3] - x_pred[3]))
            # Reasonable jump limits for static truck
            max_pos_jump_m = 0.03   # 30 mm
            max_tilt_jump_deg = 15.0
            if pos_diff > max_pos_jump_m or tilt_diff > max_tilt_jump_deg:
                is_outlier = True

        # If both very low confidence AND a big jump, drop this measurement
        if is_outlier and ellipse_conf < 0.3:
            return
        
        # Build effective measurement noise R_eff for this update
        R_eff = self.R.copy()
        
        # Scale noise by confidence: low conf → large noise (measurement trusted less)
        # ellipse_conf in [0, 1] → scale in [1.0, 6.0]
        conf_scale = 1.0 + (1.0 - ellipse_conf) * 5.0
        R_eff *= conf_scale
        
        # Strongly down-weight clear outliers (still allow slow convergence)
        if is_outlier:
            R_eff *= 25.0
        
        # Innovation (measurement residual)
        y = z - self.H @ self.x
        
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + R_eff
        
        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # State update
        self.x = self.x + K @ y
        
        # Covariance update (Joseph form for numerical stability)
        I_KH = np.eye(self.state_dim) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_eff @ K.T
        
        # Normalize normal vector again
        normal_norm = np.linalg.norm(self.x[6:9])
        if normal_norm > 1e-6:
            self.x[6:9] = self.x[6:9] / normal_norm

        self.update_count += 1
    
    def get_state(self) -> ValveState:
        """Get current filtered state"""
        if not self.initialized:
            raise RuntimeError("Filter not initialized")
        
        return ValveState(
            center_3d=self.x[0:3],
            tilt_total=float(self.x[3]),
            tilt_x=float(self.x[4]),
            tilt_y=float(self.x[5]),
            normal=self.x[6:9],
            ellipse_center=self.x[9:11],
            ellipse_axes=self.x[11:13],
            ellipse_angle=float(self.x[13]),
            ellipse_confidence=0.0  # Will be set from measurement if needed
        )
    
    def get_state_dict(self, valve_id: int, bbox: Dict, confidence: float) -> Dict:
        """Get current state as dictionary (for JSON response)"""
        state = self.get_state()
        
        # Recompute tilt from normal (more robust)
        tilt_total = np.degrees(np.arccos(np.clip(state.normal[2], -1.0, 1.0)))
        tilt_x = np.degrees(np.arctan2(state.normal[0], state.normal[2]))
        tilt_y = np.degrees(np.arctan2(state.normal[1], state.normal[2]))
        
        return {
            "valve_id": valve_id,
            "center_3d": {
                "x": round(float(state.center_3d[0]), 4),
                "y": round(float(state.center_3d[1]), 4),
                "z": round(float(state.center_3d[2]), 4)
            },
            "tilt": {
                "total_deg": round(float(tilt_total), 2),
                "x_deg": round(float(tilt_x), 2),
                "y_deg": round(float(tilt_y), 2)
            },
            "normal": {
                "x": round(float(state.normal[0]), 4),
                "y": round(float(state.normal[1]), 4),
                "z": round(float(state.normal[2]), 4)
            },
            "ellipse": {
                "center": [
                    round(float(state.ellipse_center[0]), 2),
                    round(float(state.ellipse_center[1]), 2)
                ],
                "axes": [
                    round(float(state.ellipse_axes[0]), 2),
                    round(float(state.ellipse_axes[1]), 2)
                ],
                "angle": round(float(state.ellipse_angle), 2),
                "confidence": round(float(confidence), 2)
            },
            "bbox": bbox
        }


def kalman_filter_valve_results(all_results: list) -> list:
    """
    Apply Kalman filtering to multiple valve detection results.
    
    Args:
        all_results: List of valve detection result lists (one per frame)
        
    Returns:
        Kalman-filtered valve detection results
    """
    if not all_results or len(all_results) == 0:
        return []
    
    # Group valves by valve_id across all frames
    valve_groups = {}
    
    for frame_results in all_results:
        for valve in frame_results:
            valve_id = valve.get("valve_id")
            if valve_id not in valve_groups:
                valve_groups[valve_id] = []
            valve_groups[valve_id].append(valve)
    
    # Apply Kalman filter to each valve group
    filtered_valves = []
    
    for valve_id, valve_list in sorted(valve_groups.items()):
        if len(valve_list) == 0:
            continue
        
        kf = ValveKalmanFilter(
            process_noise=0.01,      # Valves expected nearly static
            measurement_noise=0.1,   # Base sensor uncertainty
            initial_uncertainty=1.0
        )
        
        # Process all measurements
        for valve_measurement in valve_list:
            kf.predict()
            kf.update(valve_measurement)
        
        # Get final filtered state
        bbox = valve_list[0]["bbox"]  # Use bbox from first frame for drawing
        avg_confidence = float(np.mean([v["ellipse"]["confidence"] for v in valve_list]))
        
        filtered_valve = kf.get_state_dict(valve_id, bbox, avg_confidence)
        filtered_valve["frames_filtered"] = len(valve_list)
        
        filtered_valves.append(filtered_valve)
    
    return filtered_valves
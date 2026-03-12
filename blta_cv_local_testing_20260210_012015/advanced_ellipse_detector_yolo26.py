#!/usr/bin/env python3

"""
Advanced Ellipse Detector for YOLO26 segmentation pipeline.

Same pipeline as advanced_ellipse_detector, but segmentation-aware:
- Accepts optional mask_roi (YOLO seg mask); when present, uses it to get a robust
  initial ellipse (fit to mask contour) and to zero out gradients outside the mask
  so the segmentation boundary (black border) is not treated as an edge.
- When mask_roi is not provided, infers foreground from non-black pixels.
Drop-in replacement: same EllipseParams and detect() return signature; detect() adds
optional second argument mask_roi.
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass
import math
from scipy.optimize import least_squares
# Removed HAS_XIMGPROC - no longer using ximgproc


@dataclass
class EllipseParams:
    center: Tuple[float, float]
    axes: Tuple[float, float]  # (width, height)
    angle: float  # degrees
    confidence: float


class AdvancedEllipseDetector:
    def __init__(
        self,
        # Step 2: Illumination
        gaussian_sigma: float = 20.0,
        # Step 3: Texture suppression
        median_kernel: int = 5,
        bilateral_d: int = 5,
        bilateral_sigma_color: float = 50.0,
        bilateral_sigma_space: float = 50.0,
        highlight_percentile: float = 98.0,
        # Step 4: Boundary extraction
        sobel_threshold: float = 10.0,
        # Step 5: Curve selection
        min_curve_length: int = 20,
        max_curvature_variance: float = 0.5,
        # Step 6: Inner rim
        inner_rim_max_radius_ratio: float = 0.95,
        # Step 7: Fitting
        ransac_iterations: int = 200,
        ransac_threshold: float = 2.0,
    ):
        self.gaussian_sigma = gaussian_sigma
        self.median_kernel = median_kernel
        self.bilateral_d = bilateral_d
        self.bilateral_sigma_color = bilateral_sigma_color
        self.bilateral_sigma_space = bilateral_sigma_space
        self.highlight_percentile = highlight_percentile
        self.sobel_threshold = sobel_threshold
        self.min_curve_length = min_curve_length
        self.max_curvature_variance = max_curvature_variance
        self.inner_rim_max_radius_ratio = inner_rim_max_radius_ratio
        self.ransac_iterations = ransac_iterations
        self.ransac_threshold = ransac_threshold
        
        # ✅ STEP 2: Per-ROI adaptive threshold (initialized in _radial_reprojection)
        self._adaptive_threshold_base = 2.0  # Default, will be updated per ROI
    
    def step1_input_roi(self, img_bgr: np.ndarray, resize_scale: Optional[float] = None) -> np.ndarray:
        """Step 1: Convert to grayscale, optional resize"""
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        if resize_scale and resize_scale != 1.0:
            h, w = gray.shape
            gray = cv2.resize(gray, (int(w * resize_scale), int(h * resize_scale)))
        return gray
    
    def step2_illumination_normalization(self, gray: np.ndarray) -> np.ndarray:
        """Step 2: Illumination normalization using DoG (Difference of Gaussians)"""
        # Large kernel Gaussian blur
        kernel_size = int(6 * self.gaussian_sigma + 1) | 1  # Ensure odd
        blurred = cv2.GaussianBlur(gray.astype(np.float32), (kernel_size, kernel_size), self.gaussian_sigma)
        
        # Subtract blurred from original (homomorphic / DoG)
        normalized = gray.astype(np.float32) - blurred
        
        # Normalize to [0, 255]
        normalized = normalized - normalized.min()
        if normalized.max() > 0:
            normalized = (normalized / normalized.max()) * 255.0
        
        return normalized.astype(np.uint8)
    
    def step3_texture_suppression(self, img: np.ndarray) -> np.ndarray:
        """Step 3: Texture & highlight suppression"""
        # Median filter
        filtered = cv2.medianBlur(img, self.median_kernel)
        
        # Bilateral filter (low spatial, high color sigma)
        filtered = cv2.bilateralFilter(
            filtered,
            d=self.bilateral_d,
            sigmaColor=self.bilateral_sigma_color,
            sigmaSpace=self.bilateral_sigma_space
        )
        
        # Percentile clipping for extreme highlights
        p_high = np.percentile(filtered, self.highlight_percentile)
        filtered = np.clip(filtered, 0, p_high)
        
        # Renormalize
        if filtered.max() > 0:
            filtered = (filtered.astype(np.float32) / filtered.max() * 255).astype(np.uint8)
        
        return filtered
    
    def step4_boundary_extraction(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Step 4: Candidate boundary extraction using Sobel with sub-pixel localization"""
        # Sobel gradients
        gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        
        # Gradient magnitude and orientation
        mag = np.sqrt(gx**2 + gy**2)
        orientation = np.arctan2(gy, gx)
        
        # Threshold on magnitude for candidate pixels
        magnitude_thresh = mag > self.sobel_threshold
        
        # FIX 1: Sub-pixel edge localization
        # Find zero-crossing along gradient direction
        subpixel_edges = self._subpixel_edge_localization(mag, gx, gy, magnitude_thresh)
        
        return mag, orientation, magnitude_thresh, subpixel_edges
    
    def _subpixel_edge_localization(self, mag: np.ndarray, gx: np.ndarray, gy: np.ndarray, 
                                    mask: np.ndarray) -> np.ndarray:
        """FIX 1: Sub-pixel edge localization"""
        H, W = mag.shape
        subpixel_points = []
        
        # Normalize gradient direction
        mag_safe = np.maximum(mag, 1e-6)
        dx = gx / mag_safe
        dy = gy / mag_safe
        
        # For each candidate pixel, interpolate along gradient
        y_coords, x_coords = np.where(mask)
        
        for y, x in zip(y_coords, x_coords):
            if x < 1 or x >= W-1 or y < 1 or y >= H-1:
                continue
            
            # Move along gradient direction
            step = 0.5
            x_prev = x - dx[y, x] * step
            y_prev = y - dy[y, x] * step
            x_next = x + dx[y, x] * step
            y_next = y + dy[y, x] * step
            
            # Bilinear interpolation for magnitude at sub-pixel positions
            def bilinear_interp(x_pos, y_pos):
                x0, y0 = int(x_pos), int(y_pos)
                x1, y1 = min(x0 + 1, W - 1), min(y0 + 1, H - 1)
                fx, fy = x_pos - x0, y_pos - y0
                
                if 0 <= x0 < W and 0 <= y0 < H and 0 <= x1 < W and 0 <= y1 < H:
                    return (mag[y0, x0] * (1-fx) * (1-fy) +
                           mag[y0, x1] * fx * (1-fy) +
                           mag[y1, x0] * (1-fx) * fy +
                           mag[y1, x1] * fx * fy)
                return 0.0
            
            mag_prev = bilinear_interp(x_prev, y_prev)
            mag_curr = mag[y, x]
            mag_next = bilinear_interp(x_next, y_next)
            
            # Find zero-crossing / max gradient (interpolate position)
            if mag_curr > self.sobel_threshold:
                # Interpolate sub-pixel position
                if abs(mag_next - mag_prev) > 1e-6:
                    t = (mag_curr - mag_prev) / (mag_next - mag_prev)
                    t = np.clip(t, 0, 1)  # Clamp t
                    x_sub = float(x + (t - 0.5) * dx[y, x] * step)
                    y_sub = float(y + (t - 0.5) * dy[y, x] * step)
                    subpixel_points.append([x_sub, y_sub])
                else:
                    # Fallback: use pixel center
                    subpixel_points.append([float(x), float(y)])
        
        return np.array(subpixel_points, dtype=np.float32) if len(subpixel_points) > 0 else np.empty((0, 2), dtype=np.float32)
    
    def step5_curve_selection(self, magnitude: np.ndarray, orientation: np.ndarray, 
                              threshold: np.ndarray, subpixel_edges: np.ndarray) -> List[np.ndarray]:
        """Step 5: REMOVED - No longer using connected components or contour tracing"""
        # ❌ REMOVED: Connected components, contour tracing, mixing pixel/sub-pixel
        # We now rely entirely on radial reprojection for boundary points
        # Return empty list - radial reprojection will generate all points
        return []
    
    # 🔧 CHANGE 3: Removed dead code paths:
    # - _non_maximum_suppression (no longer using connected components)
    # - _refine_contour_to_subpixel (no longer using contour tracing)
    
    def step6_inner_rim_isolation(self, curves: List[np.ndarray], img_shape: Tuple[int, int]) -> List[np.ndarray]:
        """Step 6: Inner rim isolation"""
        H, W = img_shape
        center_estimate = (W / 2.0, H / 2.0)
        
        # Estimate max radius (use image diagonal)
        max_radius = min(H, W) * self.inner_rim_max_radius_ratio / 2.0
        
        filtered_curves = []
        
        for curve in curves:
            # Convert to (x, y) format
            curve_xy = curve[:, [1, 0]].astype(np.float32)  # (col, row) -> (x, y)
            
            # Compute distances from center
            distances = np.sqrt((curve_xy[:, 0] - center_estimate[0])**2 + 
                              (curve_xy[:, 1] - center_estimate[1])**2)
            
            # Keep points within expected inner-ellipse band
            # Assume inner rim is between 0.3 and 0.9 of max radius
            min_radius = max_radius * 0.3
            max_radius_band = max_radius * 0.9
            
            mask = (distances >= min_radius) & (distances <= max_radius_band)
            filtered_points = curve_xy[mask]
            
            if len(filtered_points) >= self.min_curve_length:
                filtered_curves.append(filtered_points)
        
        return filtered_curves

    def _initial_ellipse_from_mask(self, mask: np.ndarray) -> Optional[Tuple[float, float, float, float, float]]:
        """Initial ellipse (cx, cy, a, b, theta) from segmentation mask contour. Used when ROI is mask-filtered."""
        if mask is None or mask.size == 0:
            return None
        mask_bin = (mask > 0.5).astype(np.uint8) if mask.dtype != np.uint8 else mask
        contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        if len(largest) < 5:
            return None
        try:
            points = largest.astype(np.float32).reshape(-1, 1, 2)
            ellipse = cv2.fitEllipse(points)
            (cx, cy), (w, h), angle = ellipse
            if np.isfinite(cx) and np.isfinite(cy) and w > 5 and h > 5:
                return (float(cx), float(cy), float(w) / 2.0, float(h) / 2.0, float(angle))
        except Exception:
            pass
        return None
    
    def step7_ellipse_fitting(self, curves: List[np.ndarray], img: np.ndarray, 
                             magnitude: np.ndarray, gx: np.ndarray, gy: np.ndarray,
                             ellipse0_from_mask: Optional[Tuple[float, float, float, float, float]] = None) -> Optional[EllipseParams]:
        """Step 7: ROBUST minimal pipeline. When ellipse0_from_mask is set (YOLO seg), use it as initial ellipse."""
        # 0️⃣ YOLO26: prefer initial ellipse from segmentation mask
        ellipse0_params = ellipse0_from_mask
        
        # 1️⃣ Coarse ellipse from initial curves (if available and no mask prior)
        if ellipse0_params is None and len(curves) > 0:
            all_points = np.vstack(curves).astype(np.float32)
            if len(all_points) >= 5:
                try:
                    points_for_fit = all_points.reshape(-1, 1, 2)
                    ellipse0 = cv2.fitEllipse(points_for_fit)
                    (cx0, cy0), (w0, h0), angle0 = ellipse0
                    if np.isfinite(cx0) and np.isfinite(cy0) and w0 > 10 and h0 > 10:
                        ellipse0_params = (cx0, cy0, w0/2, h0/2, angle0)
                except:
                    pass
        
        # ✅ STEP 3: Better ellipse initialization per valve (ROI-aware) when no mask/curves
        if ellipse0_params is None:
            H, W = img.shape[:2]
            cx0, cy0 = W * 0.5, H * 0.5  # Center of ROI
            a0 = W * 0.45  # 45% of ROI width
            b0 = H * 0.45  # 45% of ROI height
            ellipse0_params = (cx0, cy0, a0, b0, 0.0)
        
        # 2️⃣ Modified radial reprojection: Collect MULTIPLE candidates per angle
        candidates = self._radial_reprojection(img, magnitude, gx, gy, ellipse0_params)
        
        if len(candidates) == 0:
            print(f"⚠️  No candidates found - using coarse ellipse")
            cx, cy, a, b, theta = ellipse0_params
            confidence = 30.0
            return EllipseParams(
                center=(float(cx), float(cy)),
                axes=(float(a*2), float(b*2)),
                angle=float(theta),
                confidence=float(confidence)
            )
        
        # 🔧 IMPROVEMENT 1: Require angular diversity BEFORE scoring
        unique_angles = len(np.unique([c[0] for c in candidates]))
        min_angular_diversity = int(0.3 * 360)  # 30% of 360 degrees = 108 unique angles
        
        if unique_angles < min_angular_diversity:
            print(f"⚠️  Insufficient angular diversity: {unique_angles} < {min_angular_diversity} - using coarse ellipse")
            print(f"    This prevents one bright arc from dominating the result")
            cx, cy, a, b, theta = ellipse0_params
            confidence = 30.0
            return EllipseParams(
                center=(float(cx), float(cy)),
                axes=(float(a*2), float(b*2)),
                angle=float(theta),
                confidence=float(confidence)
            )
        
        # STEP 3 & 4: Global consistency scoring - select best cluster
        best_cluster = self._global_consistency_scoring(candidates, ellipse0_params)
        
        # Improvement 1: Thin to 1 best candidate per angle (removes density bias)
        if best_cluster is not None and len(best_cluster) > 0:
            best_cluster = self._thin_candidates_by_angle(best_cluster)
        
        if best_cluster is None or len(best_cluster) == 0:
            print(f"⚠️  No valid cluster found - using coarse ellipse")
            cx, cy, a, b, theta = ellipse0_params
            confidence = 30.0
            return EllipseParams(
                center=(float(cx), float(cy)),
                axes=(float(a*2), float(b*2)),
                angle=float(theta),
                confidence=float(confidence)
            )
        
        # STEP 5: Convert best cluster to sub-pixel points
        reprojected_points = self._candidates_to_points(best_cluster, ellipse0_params)
        
        # Improvement 2: Center-from-opposites correction (geometry-aware, kills directional bias)
        cx0, cy0, a0, b0, theta0 = ellipse0_params
        center_opposite = self._center_from_opposites(reprojected_points, cx0, cy0)
        if center_opposite is not None:
            reprojected_points = reprojected_points.copy()
            reprojected_points[:, 0] += (center_opposite[0] - cx0)
            reprojected_points[:, 1] += (center_opposite[1] - cy0)
        
        # Improvement 3: Balance points by angular density (equal contribution per bin)
        if len(reprojected_points) >= 10:
            centroid = np.mean(reprojected_points, axis=0)
            reprojected_points = self._balance_points_by_angular_density(
                reprojected_points, centroid[0], centroid[1]
            )
        
        # Center validation - reduce skew (e.g. rightward bias on right-side valves)
        # Apply gentle regularization towards ROI center to correct asymmetric edge/illumination bias
        if len(reprojected_points) >= 5:
            try:
                points_for_fit = reprojected_points.reshape(-1, 1, 2).astype(np.float32)
                temp_ellipse = cv2.fitEllipse(points_for_fit)
                detected_cx, detected_cy = temp_ellipse[0]
                
                cx0, cy0, a0, b0, theta0 = ellipse0_params
                H, W = img.shape[:2]
                roi_center_x = W / 2.0
                roi_center_y = H / 2.0
                
                center_offset = np.sqrt((detected_cx - roi_center_x)**2 + (detected_cy - roi_center_y)**2)
                # Scale-invariant: offset as % of valve size (~min semi-axis)
                max_reasonable_offset = max(min(W, H) * 0.15, min(a0, b0) * 0.25)  # 15% ROI or 25% of valve
                
                if center_offset > max_reasonable_offset:
                    # Strong correction for large offset
                    blend_factor = 0.35
                    print(f"  ⚠️  Center offset large: {center_offset:.1f}px - applying {blend_factor*100:.0f}% correction")
                else:
                    # Gentle correction for smaller bias (reduces systematic skew)
                    blend_factor = 0.05 + 0.08 * min(1.0, center_offset / max(max_reasonable_offset * 0.5, 1.0))
                
                corrected_cx = detected_cx * (1 - blend_factor) + roi_center_x * blend_factor
                corrected_cy = detected_cy * (1 - blend_factor) + roi_center_y * blend_factor
                
                offset_x = corrected_cx - detected_cx
                offset_y = corrected_cy - detected_cy
                if abs(offset_x) > 0.01 or abs(offset_y) > 0.01:
                    reprojected_points[:, 0] += offset_x
                    reprojected_points[:, 1] += offset_y
            except:
                pass
        
        # Angular coverage validation
        if len(reprojected_points) >= 5:
            cx0, cy0, a0, b0, theta0 = ellipse0_params
            angles = np.arctan2(
                reprojected_points[:, 1] - cy0,
                reprojected_points[:, 0] - cx0
            )
            # Bin angles into 36 bins (10 degrees each)
            angle_bins = np.floor((angles + np.pi) / (2 * np.pi) * 36).astype(int)
            coverage = len(np.unique(angle_bins))
            
            if coverage < 28:  # < ~280° coverage
                print(f"⚠️  Angular coverage too low: {coverage}/36 bins - using coarse ellipse")
                # Use coarse ellipse as fallback
                cx, cy, a, b, theta = ellipse0_params
                confidence = 30.0  # Very low confidence
                return EllipseParams(
                    center=(float(cx), float(cy)),
                    axes=(float(a*2), float(b*2)),
                    angle=float(theta),
                    confidence=float(confidence)
                )
        
        if len(reprojected_points) < 5:
            print(f"⚠️  Radial reprojection found only {len(reprojected_points)} points - using coarse ellipse")
            # Use coarse ellipse as fallback
            cx, cy, a, b, theta = ellipse0_params
            residuals = np.array([0.0])  # No residuals for fallback
            mean_residual = 0.0
            std_residual = 0.0
            confidence = 50.0  # Low confidence for fallback
            return EllipseParams(
                center=(float(cx), float(cy)),
                axes=(float(a*2), float(b*2)),
                angle=float(theta),
                confidence=float(confidence)
            )
        
        # 3️⃣ Fit ellipse using FLOAT points only
        refined_ellipse = self._refit_ellipse_float(reprojected_points, ellipse0_params)
        
        if refined_ellipse is None:
            refined_ellipse = ellipse0_params
        
        # 4️⃣ Geometric refinement
        final_ellipse = self._geometric_refinement_improved(reprojected_points, refined_ellipse)
        
        if final_ellipse is None:
            final_ellipse = refined_ellipse
        
        # 🔴 CHANGE 3: Enforce ellipse-as-projection constraint
        final_ellipse = self._enforce_ellipse_projection_constraint(final_ellipse, ellipse0_params)
        
        # 5️⃣ Validate
        if not self._validate_ellipse_refinement(ellipse0_params, final_ellipse):
            final_ellipse = ellipse0_params
        
        cx, cy, a, b, theta = final_ellipse
        
        # 6️⃣ Diagnostic: Compute residuals
        residuals = self._compute_geometric_residuals(reprojected_points, final_ellipse)
        mean_residual = np.mean(residuals)
        std_residual = np.std(residuals) if len(residuals) > 1 else 0.0
        
        # Scale-invariant: express as % of min semi-axis
        min_axis = min(a, b)
        mean_residual_pct = (mean_residual / min_axis * 100.0) if min_axis > 0.1 else 0.0
        std_residual_pct = (std_residual / min_axis * 100.0) if min_axis > 0.1 else 0.0
        target_mean_pct, target_std_pct = 0.5, 0.4  # target: mean < 0.5%, std < 0.4%
        
        print(f"\n📊 Ellipse Residuals:")
        print(f"   Mean: {mean_residual:.4f} px ({mean_residual_pct:.2f}% of axis)")
        print(f"   Std:  {std_residual:.4f} px ({std_residual_pct:.2f}% of axis)")
        print(f"   Target: mean < {target_mean_pct}%, std < {target_std_pct}% (scale-invariant)")
        
        # Reject if residuals too high (using %)
        if mean_residual_pct > target_mean_pct or std_residual_pct > target_std_pct:
            print(f"   ⚠️  Residuals too high (mean: {mean_residual_pct:.2f}%, std: {std_residual_pct:.2f}%) - using refined ellipse anyway")
        
        # STEP 8: Confidence based on angular coverage and residual error (scale-invariant)
        if mean_residual_pct < target_mean_pct and std_residual_pct < target_std_pct:
            residual_confidence = 100.0 - (mean_residual_pct * 50.0)
        elif mean_residual_pct < 1.0 and std_residual_pct < 0.8:
            residual_confidence = 85.0 - ((mean_residual_pct - target_mean_pct) * 50.0)
        elif mean_residual_pct < 1.5 and std_residual_pct < 1.2:
            residual_confidence = 70.0 - ((mean_residual_pct - 1.0) * 66.67)
        elif mean_residual_pct < 2.5 and std_residual_pct < 2.0:
            residual_confidence = 50.0 - ((mean_residual_pct - 1.5) * 50.0)
        else:
            residual_confidence = max(0.0, 30.0 - (mean_residual_pct * 10.0))
        
        # Compute angular coverage from best cluster
        if best_cluster is not None and len(best_cluster) > 0:
            cluster_angles = [c[0] for c in best_cluster]
            unique_angles = len(np.unique(cluster_angles))
            angular_coverage_ratio = unique_angles / 360.0
        else:
            angular_coverage_ratio = 0.0
        
        # 🔧 IMPROVEMENT 4: Confidence should drop hard on low coverage
        # Combine: 60% residual quality, 40% angular coverage
        confidence = 0.6 * residual_confidence + 0.4 * (angular_coverage_ratio * 100.0)
        
        # Penalize low coverage aggressively for pose estimation
        if angular_coverage_ratio < 0.5:
            confidence *= angular_coverage_ratio
            print(f"  ⚠️  Low angular coverage ({angular_coverage_ratio*100:.1f}%) - confidence penalized")
        
        confidence = min(100.0, max(0.0, confidence))
        
        return EllipseParams(
            center=(float(cx), float(cy)),
            axes=(float(a*2), float(b*2)),
            angle=float(theta),
            confidence=float(confidence)
        )
    
    def _geometric_refinement(self, points: np.ndarray, center: Tuple[float, float],
                             axes: Tuple[float, float], angle: float) -> Optional[Tuple[float, float, float, float, float]]:
        """Stage 2: Geometric refinement using least squares"""
        cx0, cy0 = center
        a0, b0 = axes[0] / 2.0, axes[1] / 2.0
        theta0 = np.deg2rad(angle)
        
        # Initial parameters: [cx, cy, a, b, theta]
        p0 = np.array([cx0, cy0, a0, b0, theta0], dtype=np.float64)
        
        def residuals(p):
            """Geometric distance from points to ellipse"""
            cx, cy, a, b, theta = p
            if a < 1 or b < 1:
                return np.ones(len(points)) * 1e6
            
            # Transform points to ellipse coordinate system
            dx = points[:, 0] - cx
            dy = points[:, 1] - cy
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            xr = dx * cos_t + dy * sin_t
            yr = -dx * sin_t + dy * cos_t
            
            # Normalized radius (should be 1.0 for points on ellipse)
            r = np.sqrt((xr / a)**2 + (yr / b)**2)
            
            # Geometric distance: |r - 1| * min(a, b)
            return np.abs(r - 1.0) * min(a, b)
        
        try:
            result = least_squares(residuals, p0, method='lm', max_nfev=100)
            if result.success:
                cx, cy, a, b, theta = result.x
                if a > 1 and b > 1:
                    return (float(cx), float(cy), float(a), float(b), float(np.rad2deg(theta)))
        except:
            pass
        
        return None
    
    def _subpixel_boundary_from_gradients(self, img: np.ndarray, magnitude: np.ndarray,
                                         gx: np.ndarray, gy: np.ndarray,
                                         ellipse0: Tuple[float, float, float, float, float]) -> np.ndarray:
        """2️⃣ Sub-pixel edge localization using Sobel gradients directly"""
        cx0, cy0, a0, b0, theta0 = ellipse0
        H, W = img.shape[:2]
        
        # Create mask around ellipse0
        mask = np.zeros((H, W), dtype=bool)
        y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        
        # Transform to ellipse coordinate system
        dx = x_coords - cx0
        dy = y_coords - cy0
        cos_t, sin_t = np.cos(np.deg2rad(theta0)), np.sin(np.deg2rad(theta0))
        xr = dx * cos_t + dy * sin_t
        yr = -dx * sin_t + dy * cos_t
        
        # Points near ellipse boundary (within 3 pixels)
        r = np.sqrt((xr / a0)**2 + (yr / b0)**2)
        mask = np.abs(r - 1.0) < 0.15  # Within 15% of ellipse boundary
        
        # Sub-pixel localization for masked pixels
        subpixel_points = []
        y_coords, x_coords = np.where(mask)
        
        for y, x in zip(y_coords, x_coords):
            if x < 1 or x >= W-1 or y < 1 or y >= H-1:
                continue
            
            # Move along gradient normal
            mag_curr = magnitude[y, x]
            if mag_curr < self.sobel_threshold:
                continue
            
            # Normalize gradient direction
            gx_val, gy_val = gx[y, x], gy[y, x]
            mag_grad = np.sqrt(gx_val**2 + gy_val**2)
            if mag_grad < 1e-6:
                continue
            
            dx_norm = gx_val / mag_grad
            dy_norm = gy_val / mag_grad
            
            # Interpolate peak gradient location
            step = 0.5
            x_prev = x - dx_norm * step
            y_prev = y - dy_norm * step
            x_next = x + dx_norm * step
            y_next = y + dy_norm * step
            
            # Bilinear interpolation
            def bilinear_interp(x_pos, y_pos):
                x0, y0 = int(x_pos), int(y_pos)
                x1, y1 = min(x0 + 1, W - 1), min(y0 + 1, H - 1)
                fx, fy = x_pos - x0, y_pos - y0
                if 0 <= x0 < W and 0 <= y0 < H:
                    return (magnitude[y0, x0] * (1-fx) * (1-fy) +
                           magnitude[y0, x1] * fx * (1-fy) +
                           magnitude[y1, x0] * (1-fx) * fy +
                           magnitude[y1, x1] * fx * fy)
                return 0.0
            
            mag_prev = bilinear_interp(x_prev, y_prev)
            mag_next = bilinear_interp(x_next, y_next)
            
            # Interpolate sub-pixel position
            if abs(mag_next - mag_prev) > 1e-6:
                t = (mag_curr - mag_prev) / (mag_next - mag_prev)
                t = np.clip(t, 0, 1)
                x_sub = float(x + (t - 0.5) * dx_norm * step)
                y_sub = float(y + (t - 0.5) * dy_norm * step)
                subpixel_points.append([x_sub, y_sub])
        
        return np.array(subpixel_points, dtype=np.float32) if len(subpixel_points) > 0 else np.empty((0, 2), dtype=np.float32)
    
    def _enforce_angular_coverage(self, points: np.ndarray, ellipse0: Tuple[float, float, float, float, float],
                                  n_bins: int = 180) -> np.ndarray:
        """3️⃣ Enforce angular coverage - bin points by angle"""
        cx0, cy0, a0, b0, theta0 = ellipse0
        cos_t, sin_t = np.cos(np.deg2rad(theta0)), np.sin(np.deg2rad(theta0))
        
        # Convert to polar angles around ellipse0 center
        dx = points[:, 0] - cx0
        dy = points[:, 1] - cy0
        
        # Transform to ellipse coordinate system
        xr = dx * cos_t + dy * sin_t
        yr = -dx * sin_t + dy * cos_t
        
        # Compute angles
        angles = np.arctan2(yr, xr)  # Range: [-pi, pi]
        angles = (angles + np.pi) % (2 * np.pi)  # Range: [0, 2*pi]
        
        # Bin points by angle
        bin_size = 2 * np.pi / n_bins
        bins = {}
        
        for i, angle in enumerate(angles):
            bin_idx = int(angle / bin_size) % n_bins
            if bin_idx not in bins:
                bins[bin_idx] = []
            bins[bin_idx].append((i, points[i]))
        
        # Keep max 1-2 points per bin (prefer points closer to ellipse)
        selected_points = []
        for bin_idx in range(n_bins):
            if bin_idx not in bins:
                continue
            
            bin_points = bins[bin_idx]
            if len(bin_points) == 0:
                continue
            
            # Sort by distance to ellipse (prefer points on boundary)
            def dist_to_ellipse(pt_idx, pt):
                x, y = pt
                dx = x - cx0
                dy = y - cy0
                xr = dx * cos_t + dy * sin_t
                yr = -dx * sin_t + dy * cos_t
                r = np.sqrt((xr / a0)**2 + (yr / b0)**2)
                return abs(r - 1.0)
            
            bin_points.sort(key=lambda x: dist_to_ellipse(x[0], x[1]))
            # Keep top 2 points per bin
            for _, pt in bin_points[:2]:
                selected_points.append(pt)
        
        return np.array(selected_points, dtype=np.float32) if len(selected_points) > 0 else points
    
    def _radial_reprojection(self, img: np.ndarray, magnitude: np.ndarray, gx: np.ndarray, gy: np.ndarray,
                            ellipse: Tuple[float, float, float, float, float]) -> List[Tuple[float, float, float]]:
        """
        STEP 1: Modified radial reprojection - returns MULTIPLE candidates per angle
        
        Returns: List of (angle, radius, strength) tuples
        - angle: sampling direction in radians
        - radius: r_current where edge was detected
        - strength: abs(dI_dr) - gradient magnitude
        """
        cx, cy, a, b, theta = ellipse
        H, W = img.shape[:2]
        cos_t, sin_t = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
        
        # Convert to grayscale if needed
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            gray = img.astype(np.float32)
        
        # Per-ROI adaptive normalization
        roi_mean = np.mean(gray)
        roi_std = np.std(gray)
        self._adaptive_threshold_base = max(1.5, 0.08 * roi_std, 0.03 * roi_mean)
        
        # Sample angles uniformly (360 degrees)
        n_angles = 360
        angle_bins = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
        candidates = []  # List of (angle, radius, strength) tuples
        
        # Compute ellipse radius at each angle
        def ellipse_radius(angle):
            """Radius of ellipse at given angle"""
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            return (a * b) / np.sqrt((b * cos_a)**2 + (a * sin_a)**2)
        
        for target_angle in angle_bins:
            cos_a, sin_a = np.cos(target_angle), np.sin(target_angle)
            
            # STEP 7.1: Start earlier (0.6 instead of 0.85)
            r_ellipse = ellipse_radius(target_angle)
            r_start = 0.6 * r_ellipse
            r_end = 1.3 * r_ellipse
            r_step = 0.5
            
            r_current = r_start
            angle_candidates = []  # Up to 2-3 candidates per angle
            max_candidates_per_angle = 3
            
            # Store intensity samples for radial derivative
            intensity_samples = []
            r_samples = []
            
            # Track candidate boundary
            candidate_r = None
            candidate_sign = None
            candidate_detected = False
            
            while r_current <= r_end:
                # Point in ellipse coordinate system
                x_local = r_current * cos_a
                y_local = r_current * sin_a
                
                # Transform to image coordinates
                x_img = cx + x_local * cos_t - y_local * sin_t
                y_img = cy + x_local * sin_t + y_local * cos_t
                
                x_int, y_int = int(x_img), int(y_img)
                
                if 1 <= x_int < W-1 and 1 <= y_int < H-1:
                    # Bilinear interpolation for sub-pixel intensity
                    fx, fy = x_img - x_int, y_img - y_int
                    x1, y1 = min(x_int+1, W-1), min(y_int+1, H-1)
                    intensity = (
                        gray[y_int, x_int] * (1-fx) * (1-fy) +
                        gray[y_int, x1] * fx * (1-fy) +
                        gray[y1, x_int] * (1-fx) * fy +
                        gray[y1, x1] * fx * fy
                    )
                    
                    intensity_samples.append(float(intensity))
                    r_samples.append(r_current)
                    
                    # Compute radial derivative (dI_dr) using central difference
                    if len(intensity_samples) >= 3:
                        dI_dr = (intensity_samples[-1] - intensity_samples[-3]) / (2 * r_step)
                        strength = abs(dI_dr)
                        
                        # Adaptive threshold
                        local_mean = np.mean(intensity_samples[-5:]) if len(intensity_samples) >= 5 else intensity_samples[-1]
                        threshold = max(self._adaptive_threshold_base, local_mean * 0.05)
                        
                        # STEP 7.2: Don't reject based on sign flip alone - allow local maxima
                        is_strong_edge = strength > threshold
                        has_sign_flip = False
                        
                        if candidate_detected:
                            current_sign = np.sign(dI_dr) if dI_dr != 0 else candidate_sign
                            if candidate_sign != 0 and current_sign != 0 and current_sign != candidate_sign:
                                has_sign_flip = True
                        
                        # Detect candidate (gradient ring)
                        if not candidate_detected and is_strong_edge:
                            if len(intensity_samples) >= 4:
                                if len(intensity_samples) >= 5:
                                    recent_changes = [abs(intensity_samples[i] - intensity_samples[i-1]) 
                                                     for i in range(max(1, len(intensity_samples)-4), len(intensity_samples))]
                                    avg_change = np.mean(recent_changes) if recent_changes else 0.0
                                else:
                                    avg_change = abs(intensity_samples[-1] - intensity_samples[-2])
                                
                                if avg_change > 1.5:
                                    candidate_r = r_samples[-2] if len(r_samples) >= 2 else r_current
                                    candidate_sign = np.sign(dI_dr) if dI_dr != 0 else 1.0
                                    candidate_detected = True
                        
                        # Reset candidate if signal stabilizes
                        if candidate_detected:
                            if abs(dI_dr) < threshold * 0.3:
                                candidate_detected = False
                                candidate_r = None
                                candidate_sign = None
                        
                        # Collect candidate if:
                        # 1. Strong edge detected (with or without sign flip)
                        # 2. Sign flip detected (bonus, but not required)
                        if is_strong_edge and len(angle_candidates) < max_candidates_per_angle:
                            # Boost strength if sign flip detected
                            final_strength = strength * (1.5 if has_sign_flip else 1.0)
                            
                            # Use position at detection
                            best_r = r_samples[-2] if len(r_samples) >= 2 else r_current
                            best_r = max(best_r, r_ellipse * 1.01)  # Safety clamp
                            
                            angle_candidates.append((target_angle, best_r, final_strength))
                            
                            # If sign flip detected, this is a strong candidate - can stop early for this angle
                            if has_sign_flip:
                                break
                
                r_current += r_step
            
            # Add candidates for this angle (or fallback)
            if len(angle_candidates) > 0:
                candidates.extend(angle_candidates)
            else:
                # Fallback: use ellipse boundary
                best_r = r_ellipse * 1.01
                candidates.append((target_angle, best_r, 1.0))
        
        # STEP 2: Return flattened candidates list
        return candidates
    
    def _global_consistency_scoring(self, candidates: List[Tuple[float, float, float]], 
                                    ellipse: Tuple[float, float, float, float, float]) -> Optional[List[Tuple[float, float, float]]]:
        """
        STEP 3: Global consistency scoring
        
        Clusters candidates by radius and scores each cluster based on:
        - Angular coverage (% of angles)
        - Mean gradient strength
        - Radius variance (lower is better)
        
        Returns: Best cluster as list of (angle, radius, strength) tuples
        """
        if len(candidates) == 0:
            return None
        
        cx, cy, a, b, theta = ellipse
        
        # Extract radii and angles
        radii = np.array([c[1] for c in candidates])
        angles = np.array([c[0] for c in candidates])
        strengths = np.array([c[2] for c in candidates])
        
        # STEP 3: 1D clustering by radius (tolerance = 5% of mean radius, scale-invariant)
        mean_radius = np.mean(radii) if len(radii) > 0 else (a + b) / 2.0
        radius_tolerance = max(1.0, mean_radius * 0.05)  # 5% of mean radius, min 1px
        clusters = []
        
        # Simple clustering: sort by radius, group nearby points
        sorted_indices = np.argsort(radii)
        sorted_radii = radii[sorted_indices]
        sorted_angles = angles[sorted_indices]
        sorted_strengths = strengths[sorted_indices]
        
        current_cluster = []
        current_cluster_radii = []
        
        for i, idx in enumerate(sorted_indices):
            r = radii[idx]
            
            if len(current_cluster) == 0:
                # Start new cluster
                current_cluster.append(idx)
                current_cluster_radii.append(r)
            else:
                # Check if within tolerance of cluster mean
                cluster_mean_r = np.mean(current_cluster_radii)
                if abs(r - cluster_mean_r) <= radius_tolerance:
                    # Add to current cluster
                    current_cluster.append(idx)
                    current_cluster_radii.append(r)
                else:
                    # Save current cluster and start new one
                    if len(current_cluster) > 0:
                        clusters.append(current_cluster)
                    current_cluster = [idx]
                    current_cluster_radii = [r]
        
        # Don't forget the last cluster
        if len(current_cluster) > 0:
            clusters.append(current_cluster)
        
        if len(clusters) == 0:
            return None
        
        # Score each cluster
        n_angles_total = len(np.unique(angles))
        cluster_scores = []
        
        for cluster_indices in clusters:
            cluster_radii = radii[cluster_indices]
            cluster_angles = angles[cluster_indices]
            cluster_strengths = strengths[cluster_indices]
            
            # Angular coverage (% of unique angles)
            unique_angles = len(np.unique(cluster_angles))
            angular_coverage = unique_angles / max(n_angles_total, 1)
            
            # 🔧 IMPROVEMENT: Check angular distribution symmetry
            # Penalize clusters with uneven angular distribution (bias to one side)
            angle_values = np.array(cluster_angles)
            # Convert angles to [0, 2π] and compute distribution
            angle_values_norm = (angle_values + 2 * np.pi) % (2 * np.pi)
            
            # Check for angular bias (more candidates on one side)
            # Compute mean angle and check if distribution is symmetric
            if len(angle_values_norm) > 10:
                # Convert to unit vectors to compute mean direction
                unit_x = np.cos(angle_values_norm)
                unit_y = np.sin(angle_values_norm)
                mean_x = np.mean(unit_x)
                mean_y = np.mean(unit_y)
                mean_angle = np.arctan2(mean_y, mean_x)
                
                # Check angular spread - if too concentrated, penalize
                # Compute circular variance (1 - mean vector length)
                mean_vector_length = np.sqrt(mean_x**2 + mean_y**2)
                circular_variance = 1.0 - mean_vector_length
                
                # For uniform distribution, circular_variance should be close to 1
                # For biased distribution, it will be lower
                # Penalty increases as circular_variance decreases
                angular_symmetry_penalty = max(0.0, 1.0 - circular_variance * 2.0)  # Scale: 0-1
            else:
                angular_symmetry_penalty = 0.0
            
            # Mean radius
            mean_radius = np.mean(cluster_radii)
            
            # 🔧 IMPROVEMENT 2: Cap influence of gradient strength using tanh
            mean_strength = np.mean(cluster_strengths)
            max_strength = np.max(strengths) if len(strengths) > 0 else 1.0
            # Use tanh to avoid specular domination while preserving ordering
            normalized_strength = np.tanh(mean_strength / max(max_strength * 0.5, 1.0))
            
            # Radius variance (std dev)
            radius_std = np.std(cluster_radii)
            radius_variance = radius_std / max(mean_radius, 1.0)  # Normalized variance
            
            # 🔧 IMPROVEMENT 3: Penalize clusters near ellipse boundary
            # Expected radius is the mean of semi-axes
            expected_radius = (a + b) / 2.0
            boundary_penalty = abs(mean_radius - expected_radius) / max(expected_radius, 1.0)
            
            # Score: higher is better (stronger angular symmetry to reduce directional skew)
            score = (
                0.45 * angular_coverage +
                0.25 * normalized_strength -
                0.2 * radius_variance -
                0.15 * boundary_penalty -
                0.2 * angular_symmetry_penalty  # Stronger: penalize uneven distribution (e.g. rightward bias)
            )
            
            cluster_scores.append({
                'indices': cluster_indices,
                'score': score,
                'angular_coverage': angular_coverage,
                'mean_radius': mean_radius,
                'mean_strength': mean_strength,
                'radius_std': radius_std
            })
        
        # STEP 4: Select the SINGLE best cluster
        if len(cluster_scores) == 0:
            return None
        
        best_cluster = max(cluster_scores, key=lambda c: c['score'])
        
        # Convert best cluster back to (angle, radius, strength) tuples
        best_candidates = [candidates[i] for i in best_cluster['indices']]
        
        print(f"  📊 Global Consistency Scoring:")
        print(f"     Found {len(clusters)} radius clusters")
        print(f"     Best cluster: {len(best_cluster['indices'])} candidates")
        print(f"     Score: {best_cluster['score']:.3f}")
        print(f"     Angular coverage: {best_cluster['angular_coverage']*100:.1f}%")
        print(f"     Mean radius: {best_cluster['mean_radius']:.2f}px")
        print(f"     Radius std: {best_cluster['radius_std']:.2f}px")
        
        return best_candidates
    
    def _center_from_opposites(self, points: np.ndarray, cx0: float, cy0: float) -> Optional[np.ndarray]:
        """
        Improvement 2: Ellipse property - points at θ and θ+π average to the center.
        Returns median of opposite-pair midpoints, or None if insufficient pairs.
        """
        if len(points) < 6:
            return None
        angles = np.arctan2(points[:, 1] - cy0, points[:, 0] - cx0)
        angles = (angles + 2 * np.pi) % (2 * np.pi)
        
        center_estimates = []
        pair_tol = np.deg2rad(5)
        for i in range(len(angles)):
            target = (angles[i] + np.pi) % (2 * np.pi)
            diffs = np.abs(np.mod(angles - target + np.pi, 2 * np.pi) - np.pi)
            j = np.argmin(diffs)
            if i != j and diffs[j] < pair_tol:
                mid_x = 0.5 * (points[i, 0] + points[j, 0])
                mid_y = 0.5 * (points[i, 1] + points[j, 1])
                center_estimates.append([mid_x, mid_y])
        
        if len(center_estimates) >= 5:
            return np.median(center_estimates, axis=0)
        return None
    
    def _balance_points_by_angular_density(self, points: np.ndarray, cx0: float, cy0: float,
                                            n_bins: int = 36) -> np.ndarray:
        """
        Improvement 3: Equal angular contribution - duplicate points in sparse bins
        so dense regions don't dominate the fit.
        """
        angles = np.arctan2(points[:, 1] - cy0, points[:, 0] - cx0)
        angles = (angles + 2 * np.pi) % (2 * np.pi)
        bins = np.floor(angles / (2 * np.pi) * n_bins).astype(int)
        bins = np.clip(bins, 0, n_bins - 1)
        
        bin_counts = np.bincount(bins, minlength=n_bins)
        max_count = max(np.max(bin_counts), 1)
        
        balanced = []
        for b in range(n_bins):
            idx = np.where(bins == b)[0]
            if len(idx) == 0:
                continue
            n_repeat = max_count // len(idx)
            for _ in range(max(1, n_repeat)):
                balanced.append(points[idx])
        if len(balanced) == 0:
            return points
        return np.vstack(balanced).astype(np.float32)
    
    def _thin_candidates_by_angle(self, candidates: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        """
        Improvement 1: Keep only the best candidate per angle (1-degree bins).
        Uniform angular influence → removes density bias from asymmetric edges.
        """
        best_per_angle = {}
        for angle, radius, strength in candidates:
            key = int(np.round(np.rad2deg(angle))) % 360
            if key not in best_per_angle or strength > best_per_angle[key][2]:
                best_per_angle[key] = (angle, radius, strength)
        out = list(best_per_angle.values())
        out.sort(key=lambda c: c[0])
        return out
    
    def _candidates_to_points(self, candidates: List[Tuple[float, float, float]], 
                              ellipse: Tuple[float, float, float, float, float]) -> np.ndarray:
        """
        STEP 5: Convert best cluster candidates to sub-pixel points
        
        For each (angle, radius) in candidates:
        x = cx + (r * cos(angle)) * cos(theta) - (r * sin(angle)) * sin(theta)
        y = cy + (r * cos(angle)) * sin(theta) + (r * sin(angle)) * cos(theta)
        """
        cx, cy, a, b, theta = ellipse
        cos_t, sin_t = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
        
        points = []
        for angle, radius, strength in candidates:
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            
            # Transform to image coordinates
            x = cx + (radius * cos_a) * cos_t - (radius * sin_a) * sin_t
            y = cy + (radius * cos_a) * sin_t + (radius * sin_a) * cos_t
            
            points.append([float(x), float(y)])
        
        return np.array(points, dtype=np.float32) if len(points) > 0 else np.empty((0, 2), dtype=np.float32)
    
    def _thin_to_radial_maxima(self, points: np.ndarray, ellipse: Tuple[float, float, float, float, float]) -> np.ndarray:
        """5️⃣ Thin to one-pixel boundary - keep only radial maxima"""
        if len(points) == 0:
            return points
        
        cx, cy, a, b, theta = ellipse
        cos_t, sin_t = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
        
        # Group points by angle (binning)
        dx = points[:, 0] - cx
        dy = points[:, 1] - cy
        xr = dx * cos_t + dy * sin_t
        yr = -dx * sin_t + dy * cos_t
        angles = np.arctan2(yr, xr)
        radii = np.sqrt(xr**2 + yr**2)
        
        # Bin by angle
        n_bins = 360
        bin_size = 2 * np.pi / n_bins
        bins = {}
        
        for i, angle in enumerate(angles):
            bin_idx = int((angle + np.pi) / bin_size) % n_bins
            if bin_idx not in bins:
                bins[bin_idx] = []
            bins[bin_idx].append((i, radii[i], points[i]))
        
        # Keep only radial maximum per bin
        thinned = []
        for bin_idx in range(n_bins):
            if bin_idx not in bins or len(bins[bin_idx]) == 0:
                continue
            
            # Sort by radius, keep maximum
            bin_points = bins[bin_idx]
            bin_points.sort(key=lambda x: x[1], reverse=True)
            thinned.append(bin_points[0][2])  # Keep point with max radius
        
        return np.array(thinned, dtype=np.float32) if len(thinned) > 0 else points
    
    def _refit_ellipse_float(self, points: np.ndarray, ellipse0: Tuple[float, float, float, float, float]) -> Optional[Tuple[float, float, float, float, float]]:
        """6️⃣ Refit ellipse using FLOAT points only"""
        if len(points) < 5:
            return None
        
        try:
            # Use float32 points directly
            points_for_fit = points.reshape(-1, 1, 2).astype(np.float32)
            ellipse = cv2.fitEllipse(points_for_fit)
            (cx, cy), (w, h), angle = ellipse
            
            if np.isfinite(cx) and np.isfinite(cy) and w > 10 and h > 10:
                return (float(cx), float(cy), float(w/2), float(h/2), float(angle))
        except:
            pass
        
        return None
    
    def _geometric_refinement_improved(self, points: np.ndarray, ellipse: Tuple[float, float, float, float, float]) -> Optional[Tuple[float, float, float, float, float]]:
        """7️⃣ Geometric ellipse refinement - minimize true point-to-ellipse distance"""
        cx0, cy0, a0, b0, theta0 = ellipse
        
        # Initial parameters
        p0 = np.array([cx0, cy0, a0, b0, np.deg2rad(theta0)], dtype=np.float64)
        
        def residuals(p):
            """True geometric distance from points to ellipse"""
            cx, cy, a, b, theta = p
            if a < 1 or b < 1:
                return np.ones(len(points)) * 1e6
            
            # Transform points to ellipse coordinate system
            dx = points[:, 0] - cx
            dy = points[:, 1] - cy
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            xr = dx * cos_t + dy * sin_t
            yr = -dx * sin_t + dy * cos_t
            
            # Normalized radius (should be 1.0 for points on ellipse)
            r = np.sqrt((xr / a)**2 + (yr / b)**2)
            
            # True geometric distance: |r - 1| * min(a, b)
            return np.abs(r - 1.0) * min(a, b)
        
        try:
            result = least_squares(residuals, p0, method='lm', max_nfev=200, ftol=1e-3)
            if result.success:
                cx, cy, a, b, theta = result.x
                if a > 1 and b > 1:
                    # Check convergence
                    if np.linalg.norm(result.x - p0) < 1e-3:
                        return (float(cx), float(cy), float(a), float(b), float(np.rad2deg(theta)))
        except:
            pass
        
        return None
    
    def _validate_ellipse_refinement(self, ellipse0: Tuple[float, float, float, float, float],
                                    ellipse_refined: Tuple[float, float, float, float, float]) -> bool:
        """8️⃣ Validate the refined ellipse"""
        cx0, cy0, a0, b0, theta0 = ellipse0
        cx, cy, a, b, theta = ellipse_refined
        
        # Reject if axis ratio jumps > 5%
        ratio0 = min(a0, b0) / max(a0, b0)
        ratio = min(a, b) / max(a, b)
        if abs(ratio - ratio0) > 0.05:
            return False
        
        # Reject if center shift too large (5% of min semi-axis, scale-invariant)
        center_shift = np.sqrt((cx - cx0)**2 + (cy - cy0)**2)
        min_axis = min(a0, b0)
        max_center_shift = max(1.0, min_axis * 0.05)
        if center_shift > max_center_shift:
            return False
        
        # Reject if axes change dramatically (>20%)
        if abs(a - a0) / max(a0, 1e-6) > 0.2 or abs(b - b0) / max(b0, 1e-6) > 0.2:
            return False
        
        return True
    
    # 🔧 CHANGE 3: Removed _old_radial_reprojection_refinement (replaced by new _radial_reprojection)
    
    def _compute_geometric_residuals(self, points: np.ndarray, ellipse: Tuple[float, float, float, float, float]) -> np.ndarray:
        """Compute geometric distance residuals for diagnostic"""
        if len(points) == 0:
            return np.array([])
        
        cx, cy, a, b, theta = ellipse
        theta_rad = np.deg2rad(theta)
        cos_t, sin_t = np.cos(theta_rad), np.sin(theta_rad)
        
        # Transform points to ellipse coordinate system
        dx = points[:, 0] - cx
        dy = points[:, 1] - cy
        xr = dx * cos_t + dy * sin_t
        yr = -dx * sin_t + dy * cos_t
        
        # Normalized radius (should be 1.0 for points on ellipse)
        r = np.sqrt((xr / a)**2 + (yr / b)**2)
        
        # True geometric distance: |r - 1| * min(a, b)
        residuals = np.abs(r - 1.0) * min(a, b)
        
        return residuals
    
    def _enforce_ellipse_projection_constraint(self, ellipse: Tuple[float, float, float, float, float],
                                               ellipse0: Tuple[float, float, float, float, float]) -> Tuple[float, float, float, float, float]:
        """🔴 CHANGE 3: Enforce ellipse-as-projection constraint"""
        cx, cy, a, b, theta = ellipse
        cx0, cy0, a0, b0, theta0 = ellipse0
        
        # Enforce: b <= a (semi-minor <= semi-major)
        if b > a:
            a, b = b, a
            theta = (theta + 90) % 180
        
        # Reject if axes swap dramatically
        if abs(a - a0) / a0 > 0.3 or abs(b - b0) / b0 > 0.3:
            return ellipse0
        
        # Reject if center drifts too much (5% of min semi-axis, scale-invariant)
        center_shift = np.sqrt((cx - cx0)**2 + (cy - cy0)**2)
        min_axis = min(a0, b0)
        max_center_shift = max(2.0, min_axis * 0.05)
        if center_shift > max_center_shift:
            return ellipse0
        
        return (cx, cy, a, b, theta)
        
        # Points close to ellipse (r ≈ 1) are inliers
        inliers = np.sum(np.abs(r - 1.0) < 0.2)
        return inliers / len(points)
    
    # 🔧 CHANGE 3: Removed _count_inliers (no longer using RANSAC)
    
    def detect(self, img_bgr: np.ndarray, mask_roi: Optional[np.ndarray] = None):
        """Complete pipeline. mask_roi: optional (H,W) segmentation mask; if None, inferred from non-black pixels."""
        # Step 1: Input & ROI
        gray = self.step1_input_roi(img_bgr)
        
        # YOLO26: build or normalize mask so we can ignore segmentation boundary edges
        if mask_roi is not None:
            if mask_roi.shape[:2] != gray.shape[:2]:
                mask_roi = cv2.resize(mask_roi, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
            mask_bin = (mask_roi > 0.5).astype(np.uint8) if mask_roi.dtype != np.uint8 else mask_roi
        else:
            mask_bin = (gray > 15).astype(np.uint8)
        ellipse0_from_mask = self._initial_ellipse_from_mask(mask_bin)
        
        # Step 2: Illumination normalization
        normalized = self.step2_illumination_normalization(gray)
        
        # Step 3: Texture suppression
        filtered = self.step3_texture_suppression(normalized)
        
        # Step 4: Boundary extraction (with sub-pixel)
        magnitude, orientation, threshold, subpixel_edges = self.step4_boundary_extraction(filtered)
        
        # Get gradient components for radial reprojection
        gx = cv2.Sobel(filtered, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(filtered, cv2.CV_64F, 0, 1, ksize=3)
        
        # YOLO26: zero out gradient/magnitude outside mask so segmentation boundary is not an edge
        mask_float = mask_bin.astype(np.float64) / 255.0
        magnitude = magnitude * mask_float
        gx = gx * mask_float
        gy = gy * mask_float
        
        # Step 5: Curve selection (REMOVED - no longer using connected components)
        curves = self.step5_curve_selection(magnitude, orientation, threshold, subpixel_edges)
        
        # Step 6: Inner rim isolation (REMOVED - radial reprojection handles this)
        filtered_curves = curves  # Pass through - radial reprojection will generate points
        
        # Step 7: Complete sub-pixel ellipse fitting pipeline (with mask-based initial ellipse when available)
        ellipse = self.step7_ellipse_fitting(filtered_curves, filtered, magnitude, gx, gy, ellipse0_from_mask=ellipse0_from_mask)
        
        return ellipse, {
            'gray': gray,
            'normalized': normalized,
            'filtered': filtered,
            'magnitude': magnitude,
            'edges': (threshold * 255).astype(np.uint8),
            'curves': filtered_curves,
            'subpixel_edges': subpixel_edges
        }


def visualize_pipeline(roi: np.ndarray, ellipse: Optional[EllipseParams], intermediates: dict) -> np.ndarray:
    """Visualize all pipeline steps and final result"""
    H, W = roi.shape[:2] if len(roi.shape) == 2 else roi.shape[:2]
    
    # Create visualization grid
    vis = np.zeros((H * 3, W * 3, 3), dtype=np.uint8)
    
    # Row 1: Original, Grayscale, Normalized
    vis[0:H, 0:W] = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB) if len(roi.shape) == 3 else cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
    vis[0:H, W:2*W] = cv2.cvtColor(intermediates['gray'], cv2.COLOR_GRAY2RGB)
    norm_vis = cv2.applyColorMap(intermediates['normalized'], cv2.COLORMAP_JET)
    vis[0:H, 2*W:3*W] = norm_vis
    
    # Row 2: Filtered, Magnitude, Edges
    filtered_vis = cv2.cvtColor(intermediates['filtered'], cv2.COLOR_GRAY2RGB)
    vis[H:2*H, 0:W] = filtered_vis
    
    # Magnitude visualization
    mag_vis = intermediates['magnitude']
    mag_vis = (mag_vis / mag_vis.max() * 255).astype(np.uint8) if mag_vis.max() > 0 else mag_vis.astype(np.uint8)
    mag_vis = cv2.applyColorMap(mag_vis, cv2.COLORMAP_HOT)
    vis[H:2*H, W:2*W] = mag_vis
    
    # Edges
    edges_vis = cv2.cvtColor(intermediates['edges'], cv2.COLOR_GRAY2RGB)
    vis[H:2*H, 2*W:3*W] = edges_vis
    
    # Row 3: Curves, Final result
    # Draw curves
    curves_vis = cv2.cvtColor(intermediates['filtered'], cv2.COLOR_GRAY2RGB)
    for curve in intermediates['curves']:
        if len(curve) > 0:
            curve_int = curve.astype(np.int32)
            for i in range(len(curve_int) - 1):
                pt1 = tuple(curve_int[i])
                pt2 = tuple(curve_int[i+1])
                if 0 <= pt1[0] < W and 0 <= pt1[1] < H and 0 <= pt2[0] < W and 0 <= pt2[1] < H:
                    cv2.line(curves_vis, pt1, pt2, (0, 255, 0), 1)
    vis[2*H:3*H, 0:W] = curves_vis
    
    # Final result with ellipse
    final_vis = roi.copy() if len(roi.shape) == 3 else cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
    if ellipse:
        cv2.ellipse(final_vis, 
                   (ellipse.center, ellipse.axes, ellipse.angle),
                   (0, 255, 0), 2)
        center = (int(ellipse.center[0]), int(ellipse.center[1]))
        cv2.circle(final_vis, center, 5, (0, 0, 255), -1)
        cv2.putText(final_vis, f"Conf: {ellipse.confidence:.2%}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    vis[2*H:3*H, W:2*W] = final_vis
    
    # Labels
    labels = [
        "Original", "Grayscale", "Normalized",
        "Filtered", "Magnitude", "Edges",
        "Curves", "Final Result", ""
    ]
    for i, label in enumerate(labels):
        if i < 8:
            row = i // 3
            col = i % 3
            cv2.putText(vis, label, (col*W + 5, row*H + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return vis


if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    roi_path = "roi_valve_4.jpg"
    if len(sys.argv) > 1:
        roi_path = sys.argv[1]
    
    roi = cv2.imread(roi_path)
    if roi is None:
        print(f"Could not load: {roi_path}")
        sys.exit(1)
    
    detector = AdvancedEllipseDetector()
    ellipse, intermediates = detector.detect(roi)
    
    if ellipse:
        print("=" * 60)
        print("ELLIPSE DETECTED")
        print("=" * 60)
        print(f"Center: ({ellipse.center[0]:.2f}, {ellipse.center[1]:.2f})")
        print(f"Axes: ({ellipse.axes[0]:.2f}, {ellipse.axes[1]:.2f})")
        print(f"Angle: {ellipse.angle:.2f}°")
        print(f"Confidence: {ellipse.confidence:.2f}%")
        print("=" * 60)
    else:
        print("No ellipse detected")
    
    # Create visualization
    vis = visualize_pipeline(roi, ellipse, intermediates)
    cv2.imwrite("advanced_pipeline_result.jpg", vis)
    print(f"\nVisualization saved: advanced_pipeline_result.jpg")
    
    # Also save final result on ROI
    final_roi = roi.copy()
    if ellipse:
        cv2.ellipse(final_roi,
                   (ellipse.center, ellipse.axes, ellipse.angle),
                   (0, 255, 0), 2)
        center = (int(ellipse.center[0]), int(ellipse.center[1]))
        cv2.circle(final_roi, center, 5, (0, 0, 255), -1)
    cv2.imwrite("advanced_final_roi.jpg", final_roi)
    print(f"Final ROI result saved: advanced_final_roi.jpg")


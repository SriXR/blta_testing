#!/usr/bin/env python3
"""
IR-optimized ellipse detector for valve inner rim.

Designed for Orbbec Gemini 336L LEFT_IR with structured-light projector:
- IR projector projects a dense dot pattern (high-freq noise)
- Valve rim = low-frequency circular edge (the signal we want)
- Must kill dots BEFORE edge detection

Pipeline:
  1. Dot suppression  (morphological open + large median + Gaussian blur)
  2. Contrast recovery (CLAHE on the cleaned image)
  3. Specular clamp    (percentile clamp for IR hotspots)
  4. Edge detection    (Canny on heavily smoothed image)
  5. Contour-based ellipse candidates + scoring
  6. Radial refinement (on smoothed gradient, not raw — avoids dot lock-on)
  7. Geometric least-squares fit + confidence
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass
from scipy.optimize import least_squares


@dataclass
class EllipseParams:
    center: Tuple[float, float]
    axes: Tuple[float, float]  # (width, height) — full axes, not semi
    angle: float  # degrees
    confidence: float


class AdvancedEllipseDetectorIR:
    def __init__(
        self,
        # Dot suppression
        morph_kernel: int = 5,
        median_kernel: int = 9,
        dot_blur_sigma: float = 3.0,
        # Contrast
        clahe_clip: float = 3.0,
        clahe_grid: int = 4,
        # Specular
        specular_percentile: float = 95.0,
        # Edge detection
        canny_low: int = 30,
        canny_high: int = 80,
        # Contour filtering
        min_contour_points: int = 25,
        ellipse_aspect_max: float = 2.5,
        # Radial refinement
        refine_band: float = 0.15,
        refine_n_angles: int = 360,
        refine_radial_step: float = 0.4,
        refine_smooth_sigma: float = 3.0,
    ):
        self.morph_kernel = morph_kernel
        self.median_kernel = median_kernel
        self.dot_blur_sigma = dot_blur_sigma
        self.clahe_clip = clahe_clip
        self.clahe_grid = clahe_grid
        self.specular_percentile = specular_percentile
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.min_contour_points = min_contour_points
        self.ellipse_aspect_max = ellipse_aspect_max
        self.refine_band = refine_band
        self.refine_n_angles = refine_n_angles
        self.refine_radial_step = refine_radial_step
        self.refine_smooth_sigma = refine_smooth_sigma

    # ------------------------------------------------------------------
    # Step 1: Kill projector dots
    # ------------------------------------------------------------------
    def _kill_dots(self, gray: np.ndarray) -> np.ndarray:
        # Morphological opening: removes small bright dots (structuring element > dot size)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.morph_kernel, self.morph_kernel)
        )
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)

        # Large median filter: dots are isolated bright pixels, median kills them
        k = self.median_kernel if self.median_kernel % 2 == 1 else self.median_kernel + 1
        cleaned = cv2.medianBlur(opened, k)

        # Gaussian blur to smooth any remaining dot residue
        ksize = int(6 * self.dot_blur_sigma + 1) | 1
        cleaned = cv2.GaussianBlur(cleaned, (ksize, ksize), self.dot_blur_sigma)

        return cleaned

    # ------------------------------------------------------------------
    # Step 2: Contrast recovery after dot removal
    # ------------------------------------------------------------------
    def _enhance_contrast(self, img: np.ndarray) -> np.ndarray:
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip,
            tileGridSize=(self.clahe_grid, self.clahe_grid),
        )
        return clahe.apply(img)

    # ------------------------------------------------------------------
    # Step 3: Specular clamp
    # ------------------------------------------------------------------
    def _clamp_specular(self, img: np.ndarray) -> np.ndarray:
        p_hi = np.percentile(img, self.specular_percentile)
        if p_hi < 10:
            return img
        clamped = np.clip(img, 0, p_hi)
        return (clamped.astype(np.float32) / p_hi * 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # Step 4: Edge detection on cleaned image
    # ------------------------------------------------------------------
    def _detect_edges(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(gx ** 2 + gy ** 2)
        edges = cv2.Canny(img, self.canny_low, self.canny_high, apertureSize=3)
        return edges, mag

    # ------------------------------------------------------------------
    # Step 5: Contour-based ellipse candidates
    # ------------------------------------------------------------------
    def _find_ellipse_candidates(
        self, edges: np.ndarray, roi_shape: Tuple[int, int]
    ) -> List[Tuple]:
        H, W = roi_shape
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

        candidates = []
        for cnt in contours:
            if len(cnt) < self.min_contour_points:
                continue
            try:
                ell = cv2.fitEllipse(cnt)
            except cv2.error:
                continue

            (cx, cy), (w_ax, h_ax), angle = ell
            a, b = w_ax / 2.0, h_ax / 2.0
            if a < 5 or b < 5:
                continue
            if max(a, b) / min(a, b) > self.ellipse_aspect_max:
                continue
            if not (1 < cx < W - 1 and 1 < cy < H - 1):
                continue
            if a > W * 0.55 or b > H * 0.55:
                continue
            if a < W * 0.08 or b < H * 0.08:
                continue

            inlier_r = self._inlier_ratio(cnt, cx, cy, a, b, angle)
            candidates.append((cx, cy, a, b, angle, inlier_r, len(cnt)))

        return candidates

    def _inlier_ratio(self, cnt, cx, cy, a, b, angle_deg, tol=2.5) -> float:
        theta = np.deg2rad(angle_deg)
        ct, st = np.cos(theta), np.sin(theta)
        pts = cnt.reshape(-1, 2).astype(np.float64)
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        xr = dx * ct + dy * st
        yr = -dx * st + dy * ct
        r = np.sqrt((xr / max(a, 1e-6)) ** 2 + (yr / max(b, 1e-6)) ** 2)
        return float(np.sum(np.abs(r - 1.0) * min(a, b) < tol)) / max(len(pts), 1)

    def _pick_best(
        self, candidates: List[Tuple], roi_shape: Tuple[int, int]
    ) -> Optional[Tuple[float, float, float, float, float]]:
        if not candidates:
            return None
        H, W = roi_shape
        roi_cx, roi_cy = W / 2.0, H / 2.0
        diag = np.sqrt(W ** 2 + H ** 2) / 2.0

        scored = []
        for cx, cy, a, b, angle, inlier_r, n in candidates:
            cdist = np.sqrt((cx - roi_cx) ** 2 + (cy - roi_cy) ** 2) / max(diag, 1)
            size = min((a * b) / (W * H / 4.0), 1.5)
            score = (
                0.40 * inlier_r
                + 0.30 * (1.0 - cdist)
                + 0.15 * min(n / 150.0, 1.0)
                + 0.15 * min(size, 1.0)
            )
            scored.append((score, (cx, cy, a, b, angle)))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]

    # ------------------------------------------------------------------
    # Step 6: Radial refinement on SMOOTHED gradients
    # ------------------------------------------------------------------
    def _radial_refine(
        self,
        cleaned: np.ndarray,
        ellipse: Tuple[float, float, float, float, float],
    ) -> np.ndarray:
        """
        Sample radial profiles around coarse ellipse on the dot-free image.
        For each angle, find the location of maximum gradient magnitude
        in a narrow band around the expected rim radius.
        Uses smoothed gradient so dots don't dominate.
        """
        cx, cy, a, b, theta_deg = ellipse
        H, W = cleaned.shape[:2]
        cos_t = np.cos(np.deg2rad(theta_deg))
        sin_t = np.sin(np.deg2rad(theta_deg))

        # Compute smoothed gradient on the cleaned (dot-free) image
        smooth = cv2.GaussianBlur(
            cleaned.astype(np.float32),
            (0, 0),
            self.refine_smooth_sigma,
        )
        gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(gx ** 2 + gy ** 2)

        def ell_r(ang):
            ca, sa = np.cos(ang), np.sin(ang)
            return (a * b) / np.sqrt((b * ca) ** 2 + (a * sa) ** 2)

        angles = np.linspace(0, 2 * np.pi, self.refine_n_angles, endpoint=False)
        points = []
        step = self.refine_radial_step

        for ang in angles:
            r0 = ell_r(ang)
            r_lo = r0 * (1.0 - self.refine_band)
            r_hi = r0 * (1.0 + self.refine_band)
            ca, sa = np.cos(ang), np.sin(ang)

            best_val = -1.0
            best_r = r0
            r = r_lo
            while r <= r_hi:
                xl, yl = r * ca, r * sa
                xi = cx + xl * cos_t - yl * sin_t
                yi = cy + xl * sin_t + yl * cos_t
                ix, iy = int(xi), int(yi)
                if 1 <= ix < W - 1 and 1 <= iy < H - 1:
                    fx, fy = xi - ix, yi - iy
                    m = (
                        mag[iy, ix] * (1 - fx) * (1 - fy)
                        + mag[iy, ix + 1] * fx * (1 - fy)
                        + mag[iy + 1, ix] * (1 - fx) * fy
                        + mag[iy + 1, ix + 1] * fx * fy
                    )
                    # Also check gradient normal alignment with radial direction
                    g_x = (
                        gx[iy, ix] * (1 - fx) * (1 - fy)
                        + gx[iy, ix + 1] * fx * (1 - fy)
                        + gx[iy + 1, ix] * (1 - fx) * fy
                        + gx[iy + 1, ix + 1] * fx * fy
                    )
                    g_y = (
                        gy[iy, ix] * (1 - fx) * (1 - fy)
                        + gy[iy, ix + 1] * fx * (1 - fy)
                        + gy[iy + 1, ix] * (1 - fx) * fy
                        + gy[iy + 1, ix + 1] * fx * fy
                    )
                    gm = np.sqrt(g_x ** 2 + g_y ** 2)
                    if gm > 1e-6:
                        # Radial direction in image coords
                        rx = xl * cos_t - yl * sin_t
                        ry = xl * sin_t + yl * cos_t
                        rm = np.sqrt(rx ** 2 + ry ** 2)
                        if rm > 1e-6:
                            # Dot product: gradient should be parallel to radial
                            alignment = abs(g_x * rx + g_y * ry) / (gm * rm)
                            # Combined score: magnitude * alignment
                            score = m * alignment
                            if score > best_val:
                                best_val = score
                                best_r = r
                r += step

            xl, yl = best_r * ca, best_r * sa
            px = cx + xl * cos_t - yl * sin_t
            py = cy + xl * sin_t + yl * cos_t
            if 0 <= px < W and 0 <= py < H and best_val > 0:
                points.append([px, py])

        if not points:
            return np.empty((0, 2), dtype=np.float32)
        return np.array(points, dtype=np.float32)

    # ------------------------------------------------------------------
    # Step 7: Geometric least-squares refinement
    # ------------------------------------------------------------------
    def _geometric_refine(
        self,
        points: np.ndarray,
        ellipse0: Tuple[float, float, float, float, float],
    ) -> Tuple[float, float, float, float, float]:
        cx0, cy0, a0, b0, theta0 = ellipse0
        p0 = np.array([cx0, cy0, a0, b0, np.deg2rad(theta0)], dtype=np.float64)

        def residuals(p):
            cx, cy, a, b, theta = p
            if a < 3 or b < 3:
                return np.ones(len(points)) * 1e6
            dx, dy = points[:, 0] - cx, points[:, 1] - cy
            ct, st = np.cos(theta), np.sin(theta)
            xr = dx * ct + dy * st
            yr = -dx * st + dy * ct
            r = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)
            return (r - 1.0) * min(a, b)

        try:
            result = least_squares(residuals, p0, method="lm", max_nfev=300)
            cx, cy, a, b, theta = result.x
            if a > 3 and b > 3 and np.isfinite(cx):
                shift = np.sqrt((cx - cx0) ** 2 + (cy - cy0) ** 2)
                if shift < min(a0, b0) * 0.25:
                    return (cx, cy, a, b, np.rad2deg(theta))
        except Exception:
            pass
        return ellipse0

    # ------------------------------------------------------------------
    # Angular balancing
    # ------------------------------------------------------------------
    def _balance_angular(
        self, points: np.ndarray, cx: float, cy: float, n_bins: int = 36
    ) -> np.ndarray:
        if len(points) < 10:
            return points
        angles = np.arctan2(points[:, 1] - cy, points[:, 0] - cx)
        bins = ((angles + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
        counts = np.bincount(bins, minlength=n_bins)
        max_c = max(counts.max(), 1)
        balanced = []
        for b_idx in range(n_bins):
            idx = np.where(bins == b_idx)[0]
            if len(idx) == 0:
                continue
            reps = max(1, max_c // len(idx))
            for _ in range(reps):
                balanced.append(points[idx])
        return np.vstack(balanced).astype(np.float32) if balanced else points

    # ------------------------------------------------------------------
    # Confidence
    # ------------------------------------------------------------------
    def _compute_confidence(
        self, points: np.ndarray, ellipse: Tuple[float, float, float, float, float]
    ) -> float:
        cx, cy, a, b, theta_deg = ellipse
        if len(points) < 5:
            return 0.0

        theta = np.deg2rad(theta_deg)
        ct, st = np.cos(theta), np.sin(theta)
        dx, dy = points[:, 0] - cx, points[:, 1] - cy
        xr = dx * ct + dy * st
        yr = -dx * st + dy * ct
        r = np.sqrt((xr / max(a, 1e-6)) ** 2 + (yr / max(b, 1e-6)) ** 2)
        residuals = np.abs(r - 1.0) * min(a, b)
        mean_r = float(np.mean(residuals))

        angs = np.arctan2(dy, dx)
        ang_bins = ((angs + np.pi) / (2 * np.pi) * 36).astype(int) % 36
        coverage = len(np.unique(ang_bins)) / 36.0

        min_ax = min(a, b)
        mean_pct = (mean_r / max(min_ax, 1)) * 100.0

        residual_score = max(0.0, 100 - mean_pct * 40)
        coverage_score = coverage * 100.0
        conf = 0.55 * residual_score + 0.45 * coverage_score
        return float(np.clip(conf, 0, 100))

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def detect(self, img_gray: np.ndarray, depth_roi: Optional[np.ndarray] = None):
        """
        Detect ellipse in an IR ROI image.

        Args:
            img_gray:  Grayscale uint8 ROI (or BGR — auto-converted)
            depth_roi: Optional depth ROI (same spatial size) for depth masking.
                       If provided, pixels far from median depth are suppressed.

        Returns:
            (EllipseParams, intermediates_dict)
        """
        if img_gray.ndim == 3:
            gray = cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)
        else:
            gray = np.asarray(img_gray, dtype=np.uint8)

        H, W = gray.shape
        intermediates = {
            "gray": gray,
            "curves": [],
            "subpixel_edges": np.empty((0, 2), dtype=np.float32),
        }

        # Step 1: Kill projector dots
        cleaned = self._kill_dots(gray)
        intermediates["dot_cleaned"] = cleaned

        # Step 1b (optional): Depth-based mask — keep only valve-plane pixels
        if depth_roi is not None and depth_roi.shape[:2] == (H, W):
            valid_depth = depth_roi[depth_roi > 0]
            if len(valid_depth) > 20:
                med_d = float(np.median(valid_depth))
                tol = med_d * 0.12  # ±12% of median depth
                depth_mask = (depth_roi > med_d - tol) & (depth_roi < med_d + tol) & (depth_roi > 0)
                cleaned = np.where(depth_mask, cleaned, 0).astype(np.uint8)
                intermediates["depth_masked"] = cleaned

        # Step 2: Contrast recovery
        enhanced = self._enhance_contrast(cleaned)
        intermediates["normalized"] = enhanced

        # Step 3: Specular clamp
        filtered = self._clamp_specular(enhanced)
        intermediates["filtered"] = filtered

        # Step 4: Edge detection
        edges, mag = self._detect_edges(filtered)
        intermediates["edges"] = edges
        intermediates["magnitude"] = mag

        # Step 5: Contour-based candidates
        candidates = self._find_ellipse_candidates(edges, (H, W))
        coarse = self._pick_best(candidates, (H, W))

        if coarse is None:
            coarse = (W / 2.0, H / 2.0, W * 0.38, H * 0.38, 0.0)

        # Step 6: Radial refinement on cleaned (dot-free) image
        refined_pts = self._radial_refine(cleaned, coarse)

        if len(refined_pts) < 10:
            cx, cy, a, b, angle = coarse
            return (
                EllipseParams(
                    center=(float(cx), float(cy)),
                    axes=(float(a * 2), float(b * 2)),
                    angle=float(angle),
                    confidence=15.0,
                ),
                intermediates,
            )

        # Step 7: Balance + geometric refine
        balanced = self._balance_angular(refined_pts, coarse[0], coarse[1])
        final = self._geometric_refine(balanced, coarse)
        cx, cy, a, b, theta = final

        if b > a:
            a, b = b, a
            theta = (theta + 90) % 180

        confidence = self._compute_confidence(refined_pts, (cx, cy, a, b, theta))

        return (
            EllipseParams(
                center=(float(cx), float(cy)),
                axes=(float(a * 2), float(b * 2)),
                angle=float(theta),
                confidence=float(confidence),
            ),
            intermediates,
        )


# ------------------------------------------------------------------
# Standalone visualization
# ------------------------------------------------------------------
def visualize_pipeline(
    roi: np.ndarray, ellipse: Optional[EllipseParams], intermediates: dict
) -> np.ndarray:
    vis = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR) if roi.ndim == 2 else roi.copy()
    if ellipse is not None:
        center = (int(round(ellipse.center[0])), int(round(ellipse.center[1])))
        axes = (int(round(ellipse.axes[0] / 2)), int(round(ellipse.axes[1] / 2)))
        cv2.ellipse(vis, center, axes, ellipse.angle, 0, 360, (0, 255, 0), 2)
        cv2.circle(vis, center, 4, (0, 0, 255), -1)
        cv2.putText(
            vis,
            f"C=({ellipse.center[0]:.1f},{ellipse.center[1]:.1f}) conf={ellipse.confidence:.0f}%",
            (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1,
        )
    return vis


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "roi_valve_4.jpg"
    roi = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if roi is None:
        print(f"Could not load: {path}")
        sys.exit(1)

    detector = AdvancedEllipseDetectorIR()
    ellipse, inters = detector.detect(roi)

    if ellipse:
        print("=" * 50)
        print(f"Center:     ({ellipse.center[0]:.2f}, {ellipse.center[1]:.2f})")
        print(f"Axes:       ({ellipse.axes[0]:.2f}, {ellipse.axes[1]:.2f})")
        print(f"Angle:      {ellipse.angle:.2f} deg")
        print(f"Confidence: {ellipse.confidence:.1f}%")
        print("=" * 50)
    else:
        print("No ellipse detected")

    vis = visualize_pipeline(roi, ellipse, inters)
    cv2.imwrite("ir_ellipse_result.jpg", vis)
    print("Saved: ir_ellipse_result.jpg")

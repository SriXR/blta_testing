#!/usr/bin/env python3
"""
Analyze a single depth capture (.npy) and valve centers: print stats and save
visualizations so you can see what's happening at each valve (e.g. holes, reflection).

Directory layout (run from the folder that contains gemini_local_testing):
  your_cwd/
    gemini_local_testing/
      run_YYYYMMDD_HHMMSS_fN/
        valve_centers.json
        captures/
          capture_depth_01_....npy
          ...
    analyze_depth_capture.py

Usage (run from your_cwd, e.g. blta_cv_local_testing_YYYYMMDD_HHMMSS):
  python analyze_depth_capture.py <run_dir> [depth_filename.npy]

  run_dir (relative to current working directory):
    - Folder containing run_* subdirs:  gemini_local_testing   -> uses latest run_*
    - A specific run:                  gemini_local_testing/run_20260217_225920_f10

  e.g. python analyze_depth_capture.py gemini_local_testing
       python analyze_depth_capture.py gemini_local_testing capture_depth_01_20260217_225920_386.npy

If depth_filename is omitted, uses the first capture in valve_centers.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def main():
    parser = argparse.ArgumentParser(description="Analyze depth capture and valve centers")
    parser.add_argument("run_dir", type=str,
                        help="Path to gemini_local_testing or to a run_* dir (relative to cwd)")
    parser.add_argument("depth_file", type=str, nargs="?", default=None,
                        help="Depth filename (e.g. capture_depth_01_...npy). Default: first in valve_centers.json")
    parser.add_argument("--patch", type=int, default=21,
                        help="Half-size of square patch around each valve center (default 21 -> 43x43)")
    parser.add_argument("--out-by", type=int, default=1, metavar="N",
                        help="Pixels out from center for left/right/up/down (default 1; use 2+ if neighbors are 0)")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving visualization images")
    args = parser.parse_args()

    # Resolve relative to cwd so paths work from wherever you run (e.g. blta_cv_local_testing_XXX)
    cwd = Path.cwd()
    run_dir = (cwd / args.run_dir).resolve()
    centers_path = run_dir / "valve_centers.json"

    if not run_dir.is_dir():
        # Specific run may not exist (e.g. run_20260217_225920_f10); try parent and use latest run_*
        parent = run_dir.parent
        if parent.is_dir():
            run_subdirs = sorted(parent.glob("run_*"), key=lambda p: p.stat().st_mtime, reverse=True)
            if run_subdirs:
                run_dir = run_subdirs[0].resolve()
                centers_path = run_dir / "valve_centers.json"
                if centers_path.exists():
                    print(f"Note: {args.run_dir} not found; using latest run: {run_dir.name}")
                else:
                    print(f"Error: {centers_path} not found.")
                    return 1
            else:
                print(f"Error: run_dir not found: {run_dir}")
                print(f"  (cwd: {cwd})")
                return 1
        else:
            print(f"Error: run_dir not found: {run_dir}")
            print(f"  (cwd: {cwd})")
            return 1
    elif not centers_path.exists():
        # run_dir is the folder that contains run_* (e.g. gemini_local_testing); use latest run_*
        run_subdirs = sorted(run_dir.glob("run_*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not run_subdirs:
            print(f"Error: no valve_centers.json in {run_dir} and no run_* subdirs found.")
            return 1
        run_dir = run_subdirs[0].resolve()
        centers_path = run_dir / "valve_centers.json"
        if not centers_path.exists():
            print(f"Error: {centers_path} not found.")
            return 1
        print(f"Using latest run: {run_dir.name}")

    with open(centers_path, encoding="utf-8") as f:
        data = json.load(f)

    captures = data.get("captures", [])
    if not captures:
        print("Error: no captures in valve_centers.json")
        return 1

    if args.depth_file:
        depth_name = args.depth_file if args.depth_file.endswith(".npy") else args.depth_file + ".npy"
        cap = next((c for c in captures if c.get("depth_file") == depth_name), None)
        if cap is None:
            print(f"Error: no capture with depth_file={depth_name} in valve_centers.json")
            return 1
    else:
        cap = captures[0]
        depth_name = cap["depth_file"]

    depth_path = run_dir / "captures" / depth_name
    if not depth_path.exists():
        print(f"Error: depth file not found: {depth_path}")
        return 1

    depth = np.load(depth_path)
    if depth.ndim != 2:
        print(f"Error: expected 2D depth, got shape {depth.shape}")
        return 1

    H, W = depth.shape
    patch_r = args.patch
    out_by = max(1, args.out_by)

    print("=" * 60)
    print(f"Depth file: {depth_name}")
    print(f"Shape: {H} x {W}  (index as depth[cy, cx])")
    print(f"Patch around each valve: +/-{patch_r} px -> {2*patch_r+1}x{2*patch_r+1}")
    print(f"4 directions (left/right/up/down): {out_by} pixel(s) out from center")
    print("=" * 60)

    valves = cap.get("valves", [])
    patches_for_plot = []

    for v in valves:
        cx = v["cx_px"]
        cy = v["cy_px"]
        valve_id = v["valve_id"]
        iy, ix = int(cy), int(cx)
        # Value actually in the .npy at this pixel
        depth_at_center_raw = int(depth[iy, ix]) if 0 <= iy < H and 0 <= ix < W else None
        # 4 directions: left, right, up, down at N pixels out from center
        def _at(r, c):
            if 0 <= r < H and 0 <= c < W:
                return int(depth[r, c])
            return None
        depth_left = _at(iy, ix - out_by)
        depth_right = _at(iy, ix + out_by)
        depth_up = _at(iy - out_by, ix)
        depth_down = _at(iy + out_by, ix)

        y0 = max(0, int(cy) - patch_r)
        y1 = min(H, int(cy) + patch_r + 1)
        x0 = max(0, int(cx) - patch_r)
        x1 = min(W, int(cx) + patch_r + 1)
        patch = depth[y0:y1, x0:x1]

        valid = patch[patch > 0]
        n_valid = len(valid)
        n_zero = patch.size - n_valid

        if n_valid > 0:
            patch_min = int(valid.min())
            patch_max = int(valid.max())
            patch_median = float(np.median(valid))
        else:
            patch_min = patch_max = patch_median = None

        print(f"\nValve {valve_id}:  center=({cx}, {cy}) px")
        print(f"  Depth at center:     {depth_at_center_raw} mm  (value in .npy at depth[cy, cx])")
        print(f"  4 directions ({out_by} px out, mm):  left={depth_left}, right={depth_right}, up={depth_up}, down={depth_down}")
        print(f"  Patch valid pixels:  {n_valid} / {patch.size}")
        print(f"  Patch zeros:         {n_zero}")
        if patch_min is not None:
            print(f"  Patch min/max/median: {patch_min} / {patch_max} / {patch_median:.1f} mm")
        else:
            print(f"  Patch min/max/median: all zero")

        patches_for_plot.append((valve_id, patch, cx, cy, x0, y0, x1, y1))

    print("\n" + "=" * 60)

    if HAS_MATPLOTLIB and not args.no_plot:
        depth_max = int(depth.max()) if depth.max() > 0 else 1

        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        axes = axes.flatten()

        # Full depth map with centers
        ax = axes[0]
        im = ax.imshow(depth, cmap="gray", vmin=0, vmax=depth_max)
        for v in valves:
            ax.plot(v["cx_px"], v["cy_px"], "r+", markersize=10, markeredgewidth=2)
            ax.annotate(f"V{v['valve_id']}", (v["cx_px"], v["cy_px"]), color="red", fontsize=9, xytext=(5, 5), textcoords="offset points")
        ax.set_title("Depth (mm) + valve centers")
        plt.colorbar(im, ax=ax, label="mm")

        # One subplot per valve: region around center (zeros=red, valid=viridis)
        for idx, (valve_id, patch, cx, cy, x0, y0, x1, y1) in enumerate(patches_for_plot):
            ax = axes[idx + 1]
            valid = patch > 0
            vmin = int(patch[valid].min()) if valid.any() else 0
            vmax = int(patch[valid].max()) if valid.any() else depth_max
            ax.imshow(np.ma.masked_where(~valid, patch), cmap="viridis", vmin=vmin, vmax=vmax)
            ax.imshow(np.ma.masked_where(valid, patch.astype(float)), cmap="Reds", vmin=0, vmax=1, alpha=0.85)
            ax.axhline(patch.shape[0] // 2, color="white", ls="--", lw=1)
            ax.axvline(patch.shape[1] // 2, color="white", ls="--", lw=1)
            n_zero = (patch.size - valid.sum())
            ax.set_title(f"Valve {valve_id} (zeros={n_zero} red)")
            ax.set_xlabel("x")
            ax.set_ylabel("y")

        if len(patches_for_plot) < 5:
            axes[5].set_visible(False)
        plt.tight_layout()
        out_path = run_dir / f"depth_analysis_{Path(depth_name).stem}.png"
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"Saved: {out_path}")

        # Save each valve's region as a separate image for inspection
        region_dir = run_dir / "valve_regions"
        region_dir.mkdir(exist_ok=True)
        stem = Path(depth_name).stem
        for valve_id, patch, cx, cy, x0, y0, x1, y1 in patches_for_plot:
            fig2, ax2 = plt.subplots(1, 1, figsize=(6, 5))
            valid = patch > 0
            vmin = int(patch[valid].min()) if valid.any() else 0
            vmax = int(patch[valid].max()) if valid.any() else depth_max
            im_valid = ax2.imshow(np.ma.masked_where(~valid, patch), cmap="viridis", vmin=vmin, vmax=vmax)
            ax2.imshow(np.ma.masked_where(valid, patch.astype(float)), cmap="Reds", vmin=0, vmax=1, alpha=0.85)
            ax2.axhline(patch.shape[0] // 2, color="white", ls="--", lw=1)
            ax2.axvline(patch.shape[1] // 2, color="white", ls="--", lw=1)
            ax2.set_title(f"Valve {valve_id} region (red=invalid/0 mm)")
            plt.colorbar(im_valid, ax=ax2, label="depth mm")
            out_single = region_dir / f"{stem}_valve_{valve_id}.png"
            plt.savefig(out_single, dpi=120)
            plt.close(fig2)
        print(f"Saved per-valve regions: {region_dir}/")

    return 0


if __name__ == "__main__":
    sys.exit(main())

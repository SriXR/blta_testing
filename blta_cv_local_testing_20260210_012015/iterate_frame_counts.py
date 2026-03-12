#!/usr/bin/env python3
"""
Iterate Frame Counts - Run captures at multiple frame counts, collect results, and judge optimal N

Runs gemini_local_testing.py for each frame count (e.g. 5, 10, 15, 20), collects
the results, analyzes variations, and produces a final results file with a judgment
on the optimal number of frames.

Usage:
  # Run captures at 5, 10, 15 frames (camera must be ready; keep same scene for all)
  python iterate_frame_counts.py --frames 5 10 15

  # With custom output
  python iterate_frame_counts.py -f 5 10 15 20 -o final_results

  # Multiple runs per frame count for variance (run each twice)
  python iterate_frame_counts.py -f 5 10 15 --runs 2

  # Use a specific YOLO model (passed to gemini_local_testing)
  python iterate_frame_counts.py -f 5 10 15 -m models/yolo11s_5valves_trained.pt
"""

import argparse
import subprocess
import sys
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from typing import Optional, List, Tuple

import pandas as pd
import numpy as np


def parse_run_dir(name: str) -> Tuple[Optional[str], Optional[int]]:
    """Extract (timestamp, frame_count) from run_YYYYMMDD_HHMMSS_fN"""
    if not name.startswith("run_") or "_f" not in name:
        return None, None
    try:
        rest = name[4:]
        ts_part, f_part = rest.rsplit("_f", 1)
        frame_count = int(f_part)
        return ts_part, frame_count
    except (ValueError, IndexError):
        return None, None


def load_run_results(run_dir: Path) -> Optional[pd.DataFrame]:
    """Load results CSV from a run directory"""
    candidates = list(run_dir.glob("results_*.csv"))
    if not candidates:
        return None
    try:
        df = pd.read_csv(candidates[0])
        for col in ["X_m", "Y_m", "Z_m", "Tilt_deg", "Tilt_X_deg", "Tilt_Y_deg"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df
    except Exception:
        return None


def compute_run_stats(df: pd.DataFrame) -> dict:
    """Summary stats for a single run"""
    if df is None or len(df) == 0:
        return {}
    stats = {}
    for col in ["X_m", "Y_m", "Z_m", "Tilt_deg", "Tilt_X_deg", "Tilt_Y_deg"]:
        if col in df.columns:
            vals = df[col].dropna()
            if len(vals) > 0:
                stats[f"{col}_mean"] = float(vals.mean())
                stats[f"{col}_std"] = float(vals.std()) if len(vals) > 1 else 0.0
    stats["n_valves"] = len(df)
    return stats


def run_capture(script_dir: Path, num_frames: int, model_path: Optional[str] = None) -> int:
    """Run gemini_local_testing.py with given frame count. Returns exit code."""
    script = script_dir / "gemini_local_testing.py"
    if not script.exists():
        print(f"❌ Script not found: {script}")
        return 1
    cmd = [sys.executable, str(script), "--frames", str(num_frames)]
    if model_path:
        cmd.extend(["--model", model_path])
    print(f"\n{'='*60}")
    print(f"▶ Running: python gemini_local_testing.py --frames {num_frames}" + (f" --model {model_path}" if model_path else ""))
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=script_dir.parent)
    return result.returncode


def collect_and_analyze(base_dir: Path, frame_counts: List[int],
                        run_start_ts: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Collect results from run directories, grouped by frame count.
    If run_start_ts given, only include runs created at or after that time.
    Produce detail DataFrame, summary DataFrame, and judgment text.
    """
    run_start = datetime.strptime(run_start_ts, "%Y%m%d_%H%M%S") if run_start_ts else None

    runs_by_frames = defaultdict(list)
    for item in sorted(base_dir.iterdir()):
        if not item.is_dir():
            continue
        ts_part, fc = parse_run_dir(item.name)
        if ts_part is None or fc not in frame_counts:
            continue
        if run_start is not None:
            try:
                run_dt = datetime.strptime(ts_part, "%Y%m%d_%H%M%S")
                if run_dt < run_start:
                    continue
            except ValueError:
                continue
        df = load_run_results(item)
        if df is not None:
            runs_by_frames[fc].append((item.name, df))

    rows = []
    for fc in sorted(frame_counts):
        runs = runs_by_frames.get(fc, [])
        for run_name, df in runs:
            stats = compute_run_stats(df)
            rows.append({
                "frame_count": fc,
                "run": run_name,
                "n_valves": stats.get("n_valves", 0),
                "Z_mean": stats.get("Z_m_mean", np.nan),
                "Z_std": stats.get("Z_m_std", np.nan),
                "Tilt_mean": stats.get("Tilt_deg_mean", np.nan),
                "Tilt_std": stats.get("Tilt_deg_std", np.nan),
            })

    summary_rows = []
    for fc in sorted(frame_counts):
        fc_rows = [r for r in rows if r["frame_count"] == fc]
        if not fc_rows:
            summary_rows.append({
                "frame_count": fc,
                "n_runs": 0,
                "avg_Z_std": np.nan,
                "avg_Tilt_std": np.nan,
                "judgment": "no data",
            })
            continue
        avg_z = np.nanmean([r["Z_std"] for r in fc_rows])
        avg_tilt = np.nanmean([r["Tilt_std"] for r in fc_rows])
        summary_rows.append({
            "frame_count": fc,
            "n_runs": len(fc_rows),
            "avg_Z_std": avg_z,
            "avg_Tilt_std": avg_tilt,
            "judgment": "",
        })

    # Judgment: lowest avg Tilt_std wins (most stable)
    valid = [r for r in summary_rows if r["n_runs"] > 0 and not np.isnan(r["avg_Tilt_std"])]
    if valid:
        best_fc = min(valid, key=lambda r: r["avg_Tilt_std"])["frame_count"]
        for r in summary_rows:
            if r["frame_count"] == best_fc and r["n_runs"] > 0:
                r["judgment"] = "RECOMMENDED (lowest Tilt std)"
                break

    summary_df = pd.DataFrame(summary_rows)
    detail_df = pd.DataFrame(rows)

    judgment_lines = []
    judgment_lines.append("=" * 70)
    judgment_lines.append("JUDGMENT: OPTIMAL FRAME COUNT")
    judgment_lines.append("=" * 70)
    if valid:
        best_fc = min(valid, key=lambda r: r["avg_Tilt_std"])["frame_count"]
        best_tilt = min(r["avg_Tilt_std"] for r in valid)
        judgment_lines.append(f"  ► Recommended: {best_fc} frames")
        judgment_lines.append(f"    (lowest average Tilt std: {best_tilt:.2f}°)")
        judgment_lines.append("")
        judgment_lines.append("  Criteria: Lower Tilt_std = more stable, repeatable pose estimation.")
        judgment_lines.append("  Trade-off: More frames → better Kalman smoothing but longer capture time.")
    else:
        judgment_lines.append("  No valid runs to judge. Ensure captures completed successfully.")
    judgment_lines.append("=" * 70)

    judgment_text = "\n".join(judgment_lines)
    final_df = pd.concat([
        detail_df.assign(section="per_run"),
        summary_df.assign(section="summary").rename(columns={
            "frame_count": "frame_count",
            "n_runs": "n_runs",
            "avg_Z_std": "avg_Z_std",
            "avg_Tilt_std": "avg_Tilt_std",
            "judgment": "judgment",
        })
    ])
    # Simpler: just output both tables
    return detail_df, summary_df, judgment_text


def main():
    parser = argparse.ArgumentParser(
        description="Iterate over frame counts, capture, and judge optimal N"
    )
    parser.add_argument(
        "--frames", "-f",
        type=int,
        nargs="+",
        default=[5, 10, 15],
        help="Frame counts to test (default: 5 10 15)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Runs per frame count for variance (default: 1)",
    )
    parser.add_argument(
        "--base", "-b",
        type=Path,
        default=Path("gemini_local_testing"),
        help="Base directory for runs",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output basename for final results (default: final_results_TIMESTAMP)",
    )
    parser.add_argument(
        "--skip-capture",
        action="store_true",
        help="Skip capture runs; only analyze existing run directories",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="YOLO model path to pass to gemini_local_testing (same logic as main script)",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).parent
    base_dir = args.base
    base_dir.mkdir(exist_ok=True)

    run_start_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    if not args.skip_capture:
        print("=" * 70)
        print("ITERATING FRAME COUNTS - CAPTURE PHASE")
        print("=" * 70)
        print(f"Frame counts: {args.frames}")
        print(f"Runs per count: {args.runs}")
        print("Keep the same valve scene for all runs.")
        print("=" * 70)

        for fc in args.frames:
            for run_idx in range(args.runs):
                if args.runs > 1:
                    print(f"\n>>> Frame count {fc}, run {run_idx + 1}/{args.runs}")
                ret = run_capture(script_dir, fc, args.model)
                if ret != 0:
                    print(f"⚠️  Capture exited with code {ret}")
    else:
        print("Skipping capture (--skip-capture). Analyzing existing runs...")
        run_start_ts = None  # Include all runs when analyzing only

    # Analyze
    print("\n" + "=" * 70)
    print("ANALYZING RESULTS")
    print("=" * 70)

    detail_df, summary_df, judgment_text = collect_and_analyze(
        base_dir, args.frames,
        run_start_ts=None if args.skip_capture else run_start_ts,
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_basename = args.output or f"final_results_{ts}"

    out_dir = base_dir / "frame_study"
    out_dir.mkdir(exist_ok=True)

    # Save final results
    detail_path = out_dir / f"{out_basename}_detail.csv"
    summary_path = out_dir / f"{out_basename}_summary.csv"
    report_path = out_dir / f"{out_basename}_report.txt"

    detail_df.to_csv(detail_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    report_lines = []
    report_lines.append("FRAME COUNT STUDY - FINAL RESULTS")
    report_lines.append("=" * 70)
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"Frame counts tested: {args.frames}")
    report_lines.append("")
    report_lines.append("SUMMARY BY FRAME COUNT")
    report_lines.append("-" * 70)
    report_lines.append(summary_df.to_string(index=False))
    report_lines.append("")
    report_lines.append(judgment_text)
    report_lines.append("")
    report_lines.append("DETAIL (per run)")
    report_lines.append("-" * 70)
    report_lines.append(detail_df.to_string(index=False))

    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(judgment_text)
    print(f"\n✅ Final results saved to: {out_dir}/")
    print(f"   - {detail_path.name}")
    print(f"   - {summary_path.name}")
    print(f"   - {report_path.name}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

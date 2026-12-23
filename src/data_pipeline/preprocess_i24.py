"""
ACC-ready preprocessing pipeline for the I-24 trajectory dataset.

Design decisions:
- Use ONLY the authoritative original representation: I24_processed_v2.
  EAST/WEST are derived/overlapping representations and are not concatenated.
- Preserve temporal ordering within each source file.
- Build a leakage-safe temporal target:
      future_space_gap = SpaceGap(t + 1.0 second)
  using actual timestamps and nearest-time matching within a strict tolerance.
- Drop rows with missing/invalid primary features or target rather than blindly
  imputing the high-missingness radar variables.
- Do not modify data/raw.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "I24" / "version_1.1.1" / "I24_processed_v2"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_CSV = PROCESSED_DIR / "acc_ready_dataset.csv"
OUTPUT_STATS = PROCESSED_DIR / "preprocessing_statistics.json"

HORIZON_SECONDS = 1.0
MATCH_TOLERANCE_SECONDS = 0.06

PRIMARY_FEATURES = [
    "Velocity",
    "Acceleration",
    "SpaceGap",
    "L_Approach",
    "R_Approach",
    "L_Adjacent",
    "R_Adjacent",
]

REQUIRED_COLUMNS = ["Time", *PRIMARY_FEATURES]


def purge_boundary_targets(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep labels strictly before the next split's first input in one file."""
    keep = pd.Series(True, index=frame.index)
    for current, following in (("train", "validation"), ("validation", "test")):
        boundary = frame.loc[frame["split"] == following, "Time"].min()
        if pd.notna(boundary):
            keep &= (frame["split"] != current) | (frame["target_time"] < boundary)
    return frame.loc[keep].copy()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the original schema and remove index-like columns."""
    rename_map = {}
    if "Unnamed: 0" in df.columns:
        rename_map["Unnamed: 0"] = "_source_index"

    df = df.rename(columns=rename_map).copy()

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df


def prepare_file(path: Path, file_number: int, total_files: int) -> tuple[pd.DataFrame, dict]:
    """Process one source file without crossing its temporal boundary."""
    df = pd.read_csv(path)
    df = normalize_columns(df)

    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)

    # Keep only rows with valid timestamps.
    df = df.dropna(subset=["Time"]).reset_index(drop=True)

    if len(df) < 2:
        return pd.DataFrame(), {
            "file": path.name,
            "input_rows": int(len(df)),
            "output_rows": 0,
            "status": "skipped_too_few_rows",
        }

    # Build target using actual timestamps, never a fixed row offset.
    target = df[["Time", "SpaceGap"]].copy()
    target = target.rename(
        columns={"Time": "target_time", "SpaceGap": "future_space_gap"}
    )

    target_times = target["target_time"].to_numpy(dtype=float)
    current_times = df["Time"].to_numpy(dtype=float)
    desired_times = current_times + HORIZON_SECONDS

    # Search in the same file only. This prevents target leakage across files.
    positions = np.searchsorted(target_times, desired_times, side="left")
    right = np.clip(positions, 0, len(target_times) - 1)
    left = np.clip(positions - 1, 0, len(target_times) - 1)

    right_diff = np.abs(target_times[right] - desired_times)
    left_diff = np.abs(target_times[left] - desired_times)

    use_left = left_diff <= right_diff
    best_pos = np.where(use_left, left, right)
    best_diff = np.where(use_left, left_diff, right_diff)

    df["target_time"] = target_times[best_pos]
    df["future_space_gap"] = target["future_space_gap"].to_numpy(dtype=float)[best_pos]
    df["target_time_error"] = best_diff
    df["target_dt"] = df["target_time"] - df["Time"]

    # Require a genuinely future target near the requested horizon.
    target_valid = (
        np.isfinite(df["target_time"])
        & np.isfinite(df["future_space_gap"])
        & (df["target_dt"] > 0)
        & (np.abs(df["target_dt"] - HORIZON_SECONDS) <= MATCH_TOLERANCE_SECONDS)
    )

    # Validate primary features. Tiny missingness is removed, not invented.
    feature_valid = df[PRIMARY_FEATURES].notna().all(axis=1)

    physical_valid = (
        np.isfinite(df["Velocity"])
        & np.isfinite(df["Acceleration"])
        & np.isfinite(df["SpaceGap"])
        & (df["Velocity"] >= 0)
        & (df["SpaceGap"] > 0)
        & np.isfinite(df["future_space_gap"])
        & (df["future_space_gap"] > 0)
    )

    valid = target_valid & feature_valid & physical_valid

    clean = df.loc[
        valid,
        [
            "Time",
            *PRIMARY_FEATURES,
            "future_space_gap",
            "target_time",
            "target_dt",
            "target_time_error",
        ],
    ].copy()

    # Preserve provenance and temporal order.
    clean.insert(0, "source_file", path.name)
    clean.insert(1, "source_row", np.flatnonzero(valid))

    # Chronological split INSIDE each source file.
    n = len(clean)
    train_end = int(np.floor(n * 0.70))
    val_end = int(np.floor(n * 0.85))

    split = np.full(n, "test", dtype=object)
    split[:train_end] = "train"
    split[train_end:val_end] = "validation"
    clean["split"] = split
    clean = purge_boundary_targets(clean)

    stats = {
        "file": path.name,
        "boundary_rows_removed": n - len(clean),
        "input_rows": int(len(df)),
        "valid_target_rows": int(target_valid.sum()),
        "valid_feature_rows": int(feature_valid.sum()),
        "valid_physical_rows": int(physical_valid.sum()),
        "output_rows": int(len(clean)),
        "train_rows": int((clean["split"] == "train").sum()),
        "validation_rows": int((clean["split"] == "validation").sum()),
        "test_rows": int((clean["split"] == "test").sum()),
        "target_match_error_max_sec": (
            float(clean["target_time_error"].max()) if len(clean) else None
        ),
        "target_dt_min_sec": float(clean["target_dt"].min()) if len(clean) else None,
        "target_dt_max_sec": float(clean["target_dt"].max()) if len(clean) else None,
        "status": "ok",
    }

    return clean, stats


def main() -> None:
    print("=" * 70)
    print("I-24 ACC PREPROCESSING")
    print("=" * 70)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw source directory not found: {RAW_DIR}")

    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {RAW_DIR}")

    print(f"Authoritative source: {RAW_DIR}")
    print(f"CSV files discovered: {len(files)}")
    print(f"Prediction horizon: {HORIZON_SECONDS:.1f} sec")
    print(f"Timestamp matching tolerance: ±{MATCH_TOLERANCE_SECONDS:.2f} sec")
    print()
    print("EAST/WEST representations are intentionally NOT concatenated.")
    print()

    all_stats = []
    total_output = 0
    first_write = True

    if OUTPUT_CSV.exists():
        OUTPUT_CSV.unlink()

    for i, path in enumerate(files, start=1):
        print(f"[{i:03d}/{len(files):03d}] {path.name}")

        try:
            clean, stats = prepare_file(path, i, len(files))
            all_stats.append(stats)

            if not clean.empty:
                clean.to_csv(
                    OUTPUT_CSV,
                    mode="w" if first_write else "a",
                    header=first_write,
                    index=False,
                )
                first_write = False
                total_output += len(clean)

            print(
                f"       input={stats['input_rows']:,} "
                f"output={stats['output_rows']:,} "
                f"train={stats.get('train_rows', 0):,} "
                f"val={stats.get('validation_rows', 0):,} "
                f"test={stats.get('test_rows', 0):,}"
            )

        except Exception as exc:
            all_stats.append(
                {
                    "file": path.name,
                    "input_rows": 0,
                    "output_rows": 0,
                    "status": "error",
                    "error": str(exc),
                }
            )
            print(f"       ERROR: {exc}")

    if first_write:
        raise RuntimeError("No valid ACC rows were produced.")

    result = pd.read_csv(OUTPUT_CSV)

    summary = {
        "source_directory": str(RAW_DIR),
        "source_representation": "I24_processed_v2 only",
        "east_west_included": False,
        "input_file_count": len(files),
        "successfully_processed_files": sum(s["status"] == "ok" for s in all_stats),
        "error_file_count": sum(s["status"] == "error" for s in all_stats),
        "input_rows_total": int(sum(s.get("input_rows", 0) for s in all_stats)),
        "output_rows_total": int(total_output),
        "rows_removed_total": int(sum(s.get("input_rows", 0) - s.get("output_rows", 0) for s in all_stats)),
        "horizon_seconds": HORIZON_SECONDS,
        "match_tolerance_seconds": MATCH_TOLERANCE_SECONDS,
        "primary_features": PRIMARY_FEATURES,
        "target": "future_space_gap",
        "split_method": "chronological 70/15/15 per file, then purge targets reaching the next split",
        "split_counts": {
            "train": int((result["split"] == "train").sum()),
            "validation": int((result["split"] == "validation").sum()),
            "test": int((result["split"] == "test").sum()),
        },
        "target_dt_min_sec": float(result["target_dt"].min()),
        "target_dt_max_sec": float(result["target_dt"].max()),
        "target_time_error_max_sec": float(result["target_time_error"].max()),
        "feature_missing_cells_after_cleaning": int(
            result[PRIMARY_FEATURES + ["future_space_gap"]].isna().sum().sum()
        ),
        "space_gap_min_m": float(result["SpaceGap"].min()),
        "space_gap_max_m": float(result["SpaceGap"].max()),
        "future_space_gap_min_m": float(result["future_space_gap"].min()),
        "future_space_gap_max_m": float(result["future_space_gap"].max()),
        "per_file": all_stats,
    }

    with OUTPUT_STATS.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print()
    print("=" * 70)
    print("PREPROCESSING COMPLETE")
    print("=" * 70)
    print(f"Output dataset : {OUTPUT_CSV}")
    print(f"Statistics     : {OUTPUT_STATS}")
    print(f"Rows produced  : {total_output:,}")
    print()
    print("SPLIT COUNTS")
    print("-" * 70)
    for name, count in summary["split_counts"].items():
        print(f"{name:12s}: {count:,}")

    print()
    print("TARGET TIMING")
    print("-" * 70)
    print(f"Target dt min : {summary['target_dt_min_sec']:.6f} sec")
    print(f"Target dt max : {summary['target_dt_max_sec']:.6f} sec")
    print(f"Max time err  : {summary['target_time_error_max_sec']:.6f} sec")

    print()
    print("IMPORTANT")
    print("-" * 70)
    print("Raw files were not modified.")
    print("EAST/WEST files were not concatenated.")
    print("Temporal ordering was preserved.")
    print("The target uses future SpaceGap, not current SpaceGap.")
    print("Do NOT build the DNN until this output is reviewed.")


if __name__ == "__main__":
    main()

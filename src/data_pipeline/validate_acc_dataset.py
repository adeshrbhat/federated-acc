from pathlib import Path
import json
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "acc_ready_dataset.csv"
)

STATS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "preprocessing_statistics.json"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "acc_dataset_validation.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

FEATURES = [
    "Velocity",
    "Acceleration",
    "SpaceGap",
    "L_Approach",
    "R_Approach",
    "L_Adjacent",
    "R_Adjacent",
]

TARGET = "future_space_gap"

SPLITS = ["train", "validation", "test"]

# These features originate as lane-context indicators.
# Because the source data can be interpolated onto the synchronized
# time axis, valid values may be continuous numbers between 0 and 1.
LANE_CONTEXT_FEATURES = [
    "L_Approach",
    "R_Approach",
    "L_Adjacent",
    "R_Adjacent",
]


# ============================================================
# HELPERS
# ============================================================

def percentile_dict(series):
    values = series.dropna()

    if len(values) == 0:
        return {
            "p01": None,
            "p05": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p95": None,
            "p99": None,
        }

    return {
        "p01": float(values.quantile(0.01)),
        "p05": float(values.quantile(0.05)),
        "p25": float(values.quantile(0.25)),
        "p50": float(values.quantile(0.50)),
        "p75": float(values.quantile(0.75)),
        "p95": float(values.quantile(0.95)),
        "p99": float(values.quantile(0.99)),
    }


def numeric_summary(series):
    values = pd.to_numeric(series, errors="coerce")

    if values.notna().sum() == 0:
        return {
            "count": int(series.count()),
            "missing": int(series.isna().sum()),
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
            "percentiles": percentile_dict(values),
        }

    return {
        "count": int(series.count()),
        "missing": int(series.isna().sum()),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std()),
        "percentiles": percentile_dict(values),
    }


# ============================================================
# MAIN
# ============================================================

def check_boundaries(df):
    for _, group in df.groupby("source_file"):
        for current, following in zip(SPLITS, SPLITS[1:]):
            end = group.loc[group.split == current, "target_time"].max()
            start = group.loc[group.split == following, "Time"].min()
            if not end < start:
                return False
    return True


def main():

    print("=" * 70)
    print("I-24 ACC DATASET VALIDATION")
    print("=" * 70)

    print(f"Dataset:")
    print(DATASET_PATH)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"ACC dataset not found:\n{DATASET_PATH}"
        )

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("LOADING DATASET")
    print("=" * 70)

    df = pd.read_csv(DATASET_PATH)

    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns)}")

    print("\nColumns:")
    for column in df.columns:
        print(f"  - {column}")

    # --------------------------------------------------------
    # REQUIRED COLUMNS
    # --------------------------------------------------------

    required_columns = FEATURES + [TARGET, "split", "source_file", "Time", "target_time"]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    print("\n" + "=" * 70)
    print("COLUMN VALIDATION")
    print("=" * 70)

    if missing_columns:
        print("ERROR: Missing required columns:")
        for column in missing_columns:
            print(f"  - {column}")

        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    print("All required columns are present.")

    # --------------------------------------------------------
    # DATA TYPES
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("DATA TYPES")
    print("=" * 70)

    for column in FEATURES + [TARGET]:
        print(f"{column:20s} : {df[column].dtype}")

    # --------------------------------------------------------
    # MISSING VALUES
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("MISSING VALUES")
    print("=" * 70)

    missing_report = {}

    for column in FEATURES + [TARGET]:
        missing = int(df[column].isna().sum())
        percentage = missing / len(df) * 100

        missing_report[column] = {
            "missing": missing,
            "percentage": percentage,
        }

        print(
            f"{column:20s} : "
            f"{missing:8,d} "
            f"({percentage:.6f}%)"
        )

    # --------------------------------------------------------
    # DUPLICATES
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("DUPLICATE CHECK")
    print("=" * 70)

    duplicate_rows = int(df.duplicated().sum())

    print(f"Duplicate rows : {duplicate_rows:,}")

    # --------------------------------------------------------
    # FEATURE STATISTICS
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FEATURE DISTRIBUTIONS")
    print("=" * 70)

    feature_statistics = {}

    for column in FEATURES:
        stats = numeric_summary(df[column])
        feature_statistics[column] = stats

        print(f"\n{column}")
        print("-" * 50)
        print(f"Count  : {stats['count']:,}")
        print(f"Missing: {stats['missing']:,}")

        if stats["min"] is not None:
            print(f"Min    : {stats['min']:.6f}")
            print(f"Max    : {stats['max']:.6f}")
            print(f"Mean   : {stats['mean']:.6f}")
            print(f"Median : {stats['median']:.6f}")
            print(f"Std    : {stats['std']:.6f}")

    # --------------------------------------------------------
    # TARGET DISTRIBUTION
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TARGET DISTRIBUTION")
    print("=" * 70)

    target_statistics = numeric_summary(df[TARGET])

    print(f"Target: {TARGET}")
    print(f"Count  : {target_statistics['count']:,}")
    print(f"Missing: {target_statistics['missing']:,}")

    if target_statistics["min"] is not None:
        print(f"Min    : {target_statistics['min']:.6f}")
        print(f"Max    : {target_statistics['max']:.6f}")
        print(f"Mean   : {target_statistics['mean']:.6f}")
        print(f"Median : {target_statistics['median']:.6f}")
        print(f"Std    : {target_statistics['std']:.6f}")

        print("\nPercentiles:")
        for key, value in target_statistics["percentiles"].items():
            if value is not None:
                print(f"  {key:4s}: {value:.6f}")

    # --------------------------------------------------------
    # PHYSICAL VALIDITY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PHYSICAL VALIDITY CHECKS")
    print("=" * 70)

    velocity_values = pd.to_numeric(
        df["Velocity"],
        errors="coerce"
    )

    space_gap_values = pd.to_numeric(
        df["SpaceGap"],
        errors="coerce"
    )

    target_values = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    invalid_velocity = int(
        (velocity_values.dropna() < 0).sum()
    )

    invalid_space_gap = int(
        (space_gap_values.dropna() <= 0).sum()
    )

    invalid_target = int(
        (target_values.dropna() <= 0).sum()
    )

    print(f"Negative Velocity       : {invalid_velocity:,}")
    print(f"Invalid SpaceGap <= 0   : {invalid_space_gap:,}")
    print(f"Invalid target <= 0     : {invalid_target:,}")

    # --------------------------------------------------------
    # INTERPOLATED LANE CONTEXT VALIDATION
    # --------------------------------------------------------
    #
    # IMPORTANT:
    # The lane-context variables originate as binary indicators,
    # but synchronized/interpolated data can contain continuous
    # values between 0 and 1.
    #
    # Therefore, values such as 0.35, 0.72, etc. are NOT treated
    # as invalid. The validation requirement is that every valid
    # value remains within the physical/semantic range [0, 1].
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("INTERPOLATED LANE CONTEXT VALIDATION")
    print("=" * 70)

    lane_context_report = {}

    for column in LANE_CONTEXT_FEATURES:

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        non_numeric_count = int(
            df[column].notna().sum() -
            pd.to_numeric(df[column], errors="coerce").notna().sum()
        )

        below_zero = int((values < 0).sum())
        above_one = int((values > 1).sum())
        non_finite = int((~np.isfinite(values)).sum())

        lane_context_report[column] = {
            "minimum": (
                float(values.min())
                if len(values) > 0 else None
            ),
            "maximum": (
                float(values.max())
                if len(values) > 0 else None
            ),
            "unique_values": int(values.nunique()),
            "non_numeric_values": non_numeric_count,
            "non_finite_values": non_finite,
            "below_zero": below_zero,
            "above_one": above_one,
        }

        print(f"\n{column}")

        if len(values) > 0:
            print(f"Minimum          : {values.min():.6f}")
            print(f"Maximum          : {values.max():.6f}")
            print(f"Unique values    : {values.nunique():,}")
        else:
            print("No valid numeric values found.")

        print(f"Non-numeric      : {non_numeric_count:,}")
        print(f"Non-finite       : {non_finite:,}")
        print(f"Below 0          : {below_zero:,}")
        print(f"Above 1          : {above_one:,}")

    lane_context_range_valid = all(
        report["non_numeric_values"] == 0
        and report["non_finite_values"] == 0
        and report["below_zero"] == 0
        and report["above_one"] == 0
        for report in lane_context_report.values()
    )

    print("\nLane-context range validation: "
          + ("PASS" if lane_context_range_valid else "FAIL"))

    # --------------------------------------------------------
    # SPLIT VALIDATION
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SPLIT VALIDATION")
    print("=" * 70)

    split_counts = df["split"].value_counts(dropna=False)

    for split_name, count in split_counts.items():
        print(f"{str(split_name):12s}: {int(count):,}")

    missing_split = int(df["split"].isna().sum())

    print(f"Missing split: {missing_split:,}")

    expected_total = sum(
        int(split_counts.get(split, 0))
        for split in SPLITS
    )

    print(f"\nExpected total from splits : {expected_total:,}")
    print(f"Actual total               : {len(df):,}")

    split_count_match = expected_total == len(df)

    print(
        "Split count consistency    : "
        + ("PASS" if split_count_match else "FAIL")
    )

    # --------------------------------------------------------
    # SPLIT DUPLICATE CHECK
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CROSS-SPLIT DUPLICATE CHECK")
    print("=" * 70)

    # If an explicit source/time identifier exists, use it.
    identity_columns = [
        column
        for column in [
            "source_file",
            "Time",
            "Velocity",
            "Acceleration",
            "SpaceGap",
            TARGET,
        ]
        if column in df.columns
    ]

    cross_split_duplicates = None

    if len(identity_columns) >= 2:

        identity_df = df[identity_columns].copy()

        duplicate_identity = identity_df.duplicated(
            keep=False
        )

        duplicated_rows = df.loc[
            duplicate_identity,
            ["split"] + identity_columns
        ].copy()

        if len(duplicated_rows) > 0:

            split_counts_for_duplicates = (
                duplicated_rows
                .groupby(identity_columns)["split"]
                .nunique()
            )

            cross_split_groups = int(
                (split_counts_for_duplicates > 1).sum()
            )

            cross_split_duplicates = cross_split_groups

        else:
            cross_split_duplicates = 0

        print(
            f"Identity columns used: "
            f"{', '.join(identity_columns)}"
        )

        print(
            f"Cross-split duplicate groups: "
            f"{cross_split_duplicates:,}"
        )

    else:

        print(
            "Could not perform identity-based cross-split "
            "duplicate check."
        )

    # --------------------------------------------------------
    # TEMPORAL ORDER CHECK
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TEMPORAL ORDER CHECK")
    print("=" * 70)

    temporal_report = {}

    if "Time" in df.columns:

        for split_name in SPLITS:

            split_df = df[
                df["split"] == split_name
            ].copy()

            if len(split_df) == 0:
                continue

            times = pd.to_numeric(
                split_df["Time"],
                errors="coerce"
            ).dropna()

            differences = times.diff().dropna()

            negative_deltas = int(
                (differences < 0).sum()
            )

            temporal_report[split_name] = {
                "rows": int(len(split_df)),
                "negative_time_deltas": negative_deltas,
                "min_time": float(times.min()),
                "max_time": float(times.max()),
            }

            print(f"\n{split_name}")
            print(f"Rows                 : {len(split_df):,}")
            print(
                f"Negative time deltas : "
                f"{negative_deltas:,}"
            )
            print(f"Min Time             : {times.min():.6f}")
            print(f"Max Time             : {times.max():.6f}")

    else:

        print(
            "Time column not present; "
            "temporal validation skipped."
        )

    # --------------------------------------------------------
    # TARGET TIMING
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TARGET TIMING CHECK")
    print("=" * 70)

    target_timing_report = {}

    if "Time" in df.columns and "target_time" in df.columns:

        current_time = pd.to_numeric(
            df["Time"],
            errors="coerce"
        )

        target_time = pd.to_numeric(
            df["target_time"],
            errors="coerce"
        )

        target_dt = target_time - current_time

        valid_dt = target_dt.dropna()

        if len(valid_dt) > 0:

            timing_min = float(valid_dt.min())
            timing_max = float(valid_dt.max())
            timing_mean = float(valid_dt.mean())
            timing_error = float(
                (valid_dt - 1.0).abs().max()
            )

            print(f"Target dt min : {timing_min:.6f} sec")
            print(f"Target dt max : {timing_max:.6f} sec")
            print(f"Target dt mean: {timing_mean:.6f} sec")
            print(
                f"Max error from 1 sec: "
                f"{timing_error:.6f} sec"
            )

            target_timing_report = {
                "min": timing_min,
                "max": timing_max,
                "mean": timing_mean,
                "max_error_from_1_sec": timing_error,
            }

        else:
            print("No valid target timing values found.")

    else:

        print(
            "Time/target_time columns unavailable; "
            "target timing check skipped."
        )

    # --------------------------------------------------------
    # OVERALL PASS/FAIL
    # --------------------------------------------------------

    checks = {
        "required_columns": len(missing_columns) == 0,
        "no_duplicate_rows": duplicate_rows == 0,
        "no_invalid_velocity": invalid_velocity == 0,
        "no_invalid_space_gap": invalid_space_gap == 0,
        "no_invalid_target": invalid_target == 0,
        "split_counts_consistent": split_count_match,
        "no_missing_split": missing_split == 0,
        "lane_context_range_valid": lane_context_range_valid,
    }

    if temporal_report:

        checks["temporal_ordering"] = all(
            report["negative_time_deltas"] == 0
            for report in temporal_report.values()
        )

    if cross_split_duplicates is not None:

        checks["no_cross_split_duplicates"] = (
            cross_split_duplicates == 0
        )

    if target_timing_report:

        checks["target_timing_valid"] = (
            target_timing_report["max_error_from_1_sec"]
            <= 0.06
        )

    checks["targets_before_next_split"] = check_boundaries(df)
    test = df.loc[df.split == "test"]
    y = test[TARGET]
    errors = test.SpaceGap - y
    variance = ((y - y.mean()) ** 2).sum()
    baseline = {
        "MAE": float(errors.abs().mean()),
        "RMSE": float(np.sqrt((errors ** 2).mean())),
        "R2": float(1 - (errors ** 2).sum() / variance) if variance else None,
    } if len(test) else None
    overall_pass = all(checks.values())

    print("\n" + "=" * 70)
    print("VALIDATION RESULT")
    print("=" * 70)

    for check_name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(
            f"{check_name:32s}: {status}"
        )

    print("\n" + "-" * 70)

    if overall_pass:
        print("OVERALL RESULT: PASS")
        print(
            "The ACC-ready dataset passed all implemented "
            "validation checks."
        )
    else:
        print("OVERALL RESULT: REVIEW REQUIRED")
        print(
            "One or more validation checks require "
            "investigation before model training."
        )

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    report = {
        "dataset": str(DATASET_PATH),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "features": FEATURES,
        "target": TARGET,
        "missing_values": missing_report,
        "duplicate_rows": duplicate_rows,
        "feature_statistics": feature_statistics,
        "target_statistics": target_statistics,
        "physical_validity": {
            "invalid_velocity": invalid_velocity,
            "invalid_space_gap": invalid_space_gap,
            "invalid_target": invalid_target,
        },
        "lane_context_validation": lane_context_report,
        "split_counts": {
            str(key): int(value)
            for key, value in split_counts.items()
        },
        "temporal_validation": temporal_report,
        "target_timing": target_timing_report,
        "cross_split_duplicate_groups": cross_split_duplicates,
        "checks": checks,
        "overall_pass": overall_pass,
        "persistence_test": baseline,
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2
        )

    print("\nValidation report:")
    print(REPORT_PATH)

    print("\n" + "=" * 70)
    print("VALIDATION COMPLETE")
    print("=" * 70)


    if not overall_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

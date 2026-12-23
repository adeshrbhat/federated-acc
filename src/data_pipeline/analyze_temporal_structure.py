from pathlib import Path
import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "I24"
    / "version_1.1.1"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def inspect_file(path, label):

    print("\n" + "=" * 70)
    print(label)
    print("=" * 70)

    print("File:")
    print(path)

    df = pd.read_csv(path)

    # Standardize Time
    df["Time"] = pd.to_numeric(
        df["Time"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["Time"]
    )

    df = df.sort_values(
        "Time"
    ).reset_index(drop=True)

    print(f"\nRows: {len(df):,}")

    if len(df) < 2:
        print("Not enough rows for temporal analysis.")
        return None

    # --------------------------------------------------------
    # Time differences
    # --------------------------------------------------------

    dt = df["Time"].diff().dropna()

    print("\nTIME STATISTICS")
    print("-" * 70)

    print(
        f"Minimum dt : {dt.min():.9f} seconds"
    )

    print(
        f"Maximum dt : {dt.max():.9f} seconds"
    )

    print(
        f"Mean dt    : {dt.mean():.9f} seconds"
    )

    print(
        f"Median dt  : {dt.median():.9f} seconds"
    )

    print(
        f"Std dt     : {dt.std():.9f} seconds"
    )

    # --------------------------------------------------------
    # Common intervals
    # --------------------------------------------------------

    rounded_dt = dt.round(6)

    print("\nMOST COMMON TIME INTERVALS")
    print("-" * 70)

    counts = rounded_dt.value_counts().head(15)

    for interval, count in counts.items():

        percentage = (
            count / len(dt) * 100
        )

        print(
            f"{interval:.6f} sec : "
            f"{count:,} rows "
            f"({percentage:.2f}%)"
        )

    # --------------------------------------------------------
    # Time gaps
    # --------------------------------------------------------

    median_dt = dt.median()

    large_gaps = dt[
        dt > median_dt * 2
    ]

    print("\nTEMPORAL GAPS")
    print("-" * 70)

    print(
        f"Gaps > 2 × median : "
        f"{len(large_gaps):,}"
    )

    if len(large_gaps) > 0:

        print(
            f"Largest gap       : "
            f"{large_gaps.max():.6f} sec"
        )

    # --------------------------------------------------------
    # SpaceGap validity
    # --------------------------------------------------------

    if "SpaceGap" in df.columns:

        space_gap = pd.to_numeric(
            df["SpaceGap"],
            errors="coerce"
        )

        valid_space_gap = (
            space_gap.notna()
            & np.isfinite(space_gap)
            & (space_gap > 0)
        )

        print("\nSPACE GAP")
        print("-" * 70)

        print(
            f"Valid positive values : "
            f"{valid_space_gap.sum():,}"
        )

        print(
            f"Missing/invalid       : "
            f"{(~valid_space_gap).sum():,}"
        )

        print(
            f"Minimum valid         : "
            f"{space_gap[valid_space_gap].min():.4f} m"
        )

        print(
            f"Maximum valid         : "
            f"{space_gap[valid_space_gap].max():.4f} m"
        )

    # --------------------------------------------------------
    # Time range
    # --------------------------------------------------------

    print("\nTIME RANGE")
    print("-" * 70)

    print(
        f"Start : {df['Time'].min():.6f}"
    )

    print(
        f"End   : {df['Time'].max():.6f}"
    )

    print(
        f"Duration : "
        f"{df['Time'].max() - df['Time'].min():.2f} seconds"
    )

    return {
        "label": label,
        "rows": len(df),
        "time_start": df["Time"].min(),
        "time_end": df["Time"].max(),
        "duration_seconds": (
            df["Time"].max()
            - df["Time"].min()
        ),
        "median_dt": median_dt,
        "mean_dt": dt.mean(),
        "min_dt": dt.min(),
        "max_dt": dt.max(),
        "large_gaps": len(large_gaps),
    }


def compare_time_overlap(
    original_file,
    direction_file,
    direction_name
):

    print("\n" + "=" * 70)
    print(f"OVERLAP CHECK — {direction_name}")
    print("=" * 70)

    original = pd.read_csv(
        original_file,
        usecols=["Time"]
    )

    direction = pd.read_csv(
        direction_file,
        usecols=["Time"]
    )

    original["Time"] = pd.to_numeric(
        original["Time"],
        errors="coerce"
    )

    direction["Time"] = pd.to_numeric(
        direction["Time"],
        errors="coerce"
    )

    original_times = set(
        original["Time"]
        .dropna()
        .round(6)
    )

    direction_times = set(
        direction["Time"]
        .dropna()
        .round(6)
    )

    intersection = (
        original_times
        & direction_times
    )

    print(
        f"Original unique timestamps : "
        f"{len(original_times):,}"
    )

    print(
        f"{direction_name} unique timestamps : "
        f"{len(direction_times):,}"
    )

    print(
        f"Exact timestamp overlap     : "
        f"{len(intersection):,}"
    )

    if direction_times:

        percentage = (
            len(intersection)
            / len(direction_times)
            * 100
        )

        print(
            f"Overlap percentage          : "
            f"{percentage:.4f}%"
        )


def main():

    print("\n")
    print("#" * 70)
    print("I-24 TEMPORAL STRUCTURE ANALYSIS")
    print("#" * 70)

    original_dir = (
        DATASET_ROOT
        / "I24_processed_v2"
    )

    east_dir = (
        DATASET_ROOT
        / "I24_processed_v2_preprocessed_east"
    )

    west_dir = (
        DATASET_ROOT
        / "I24_processed_v2_preprocessed_west"
    )

    original_file = next(
        original_dir.glob("*.csv")
    )

    east_file = next(
        east_dir.glob("*.csv")
    )

    west_file = next(
        west_dir.glob("*.csv")
    )

    # --------------------------------------------------------
    # Temporal analysis
    # --------------------------------------------------------

    results = []

    result = inspect_file(
        original_file,
        "ORIGINAL I24 FILE"
    )

    if result:
        results.append(result)

    result = inspect_file(
        east_file,
        "EAST PREPROCESSED FILE"
    )

    if result:
        results.append(result)

    result = inspect_file(
        west_file,
        "WEST PREPROCESSED FILE"
    )

    if result:
        results.append(result)

    # --------------------------------------------------------
    # Compare timestamps
    # --------------------------------------------------------

    compare_time_overlap(
        original_file,
        east_file,
        "EAST"
    )

    compare_time_overlap(
        original_file,
        west_file,
        "WEST"
    )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    if results:

        summary = pd.DataFrame(
            results
        )

        output = (
            OUTPUT_DIR
            / "temporal_structure_summary.csv"
        )

        summary.to_csv(
            output,
            index=False
        )

        print("\n" + "=" * 70)
        print("ANALYSIS COMPLETE")
        print("=" * 70)

        print(
            f"\nSaved summary:\n{output}"
        )


if __name__ == "__main__":
    main()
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


TARGET_COLUMNS = [
    "Velocity",
    "Acceleration",
    "SpaceGap",
    "LateralDistance",
    "RelativeVelocity",
    "Score",
    "L_Approach",
    "R_Approach",
    "L_Adjacent",
    "R_Adjacent",
]


def standardize_columns(df):

    columns = []

    for i, column in enumerate(df.columns):

        name = str(column).strip()

        if name == "" or name.lower().startswith("unnamed"):
            name = f"unnamed_column_{i}"

        columns.append(name)

    df.columns = columns

    return df


def main():

    print("=" * 70)
    print("I-24 ACC FEATURE PROFILE")
    print("=" * 70)

    csv_files = sorted(
        DATASET_ROOT.rglob("*.csv")
    )

    print(f"\nFiles: {len(csv_files)}")

    stats = {}

    for column in TARGET_COLUMNS:

        stats[column] = {
            "files_present": 0,
            "total_values": 0,
            "missing_values": 0,
            "numeric_values": 0,
            "non_numeric_values": 0,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
        }

    for index, file_path in enumerate(csv_files, 1):

        print(
            f"[{index:03d}/{len(csv_files):03d}] "
            f"{file_path.name}"
        )

        try:

            df = pd.read_csv(file_path)
            df = standardize_columns(df)

        except Exception as exc:

            print(f"  ERROR: {exc}")
            continue

        for column in TARGET_COLUMNS:

            if column not in df.columns:
                continue

            stats[column]["files_present"] += 1

            series = df[column]

            stats[column]["total_values"] += len(series)

            missing = series.isna().sum()

            stats[column]["missing_values"] += int(missing)

            numeric = pd.to_numeric(
                series,
                errors="coerce"
            )

            numeric_count = numeric.notna().sum()

            stats[column]["numeric_values"] += int(
                numeric_count
            )

            stats[column]["non_numeric_values"] += int(
                len(series) - numeric_count - missing
            )

            valid = numeric.dropna()

            if len(valid) > 0:

                current_min = float(valid.min())
                current_max = float(valid.max())

                if (
                    stats[column]["minimum"] is None
                    or current_min < stats[column]["minimum"]
                ):
                    stats[column]["minimum"] = current_min

                if (
                    stats[column]["maximum"] is None
                    or current_max > stats[column]["maximum"]
                ):
                    stats[column]["maximum"] = current_max

    # --------------------------------------------------------
    # Second pass for mean / median
    # --------------------------------------------------------

    combined_values = {
        column: []
        for column in TARGET_COLUMNS
    }

    for file_path in csv_files:

        try:

            df = pd.read_csv(file_path)
            df = standardize_columns(df)

        except Exception:
            continue

        for column in TARGET_COLUMNS:

            if column not in df.columns:
                continue

            numeric = pd.to_numeric(
                df[column],
                errors="coerce"
            ).dropna()

            if len(numeric) > 0:

                combined_values[column].append(
                    numeric
                )

    for column in TARGET_COLUMNS:

        if combined_values[column]:

            values = pd.concat(
                combined_values[column],
                ignore_index=True
            )

            stats[column]["mean"] = float(
                values.mean()
            )

            stats[column]["median"] = float(
                values.median()
            )

    # --------------------------------------------------------
    # Calculate missing percentages
    # --------------------------------------------------------

    for column in TARGET_COLUMNS:

        total = stats[column]["total_values"]

        if total > 0:

            stats[column]["missing_percentage"] = round(
                stats[column]["missing_values"]
                / total
                * 100,
                4
            )

        else:

            stats[column]["missing_percentage"] = 0.0

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    profile_df = pd.DataFrame.from_dict(
        stats,
        orient="index"
    )

    profile_df.index.name = "feature"

    output_file = (
        OUTPUT_DIR
        / "acc_feature_profile.csv"
    )

    profile_df.to_csv(output_file)

    print("\n")
    print("=" * 70)
    print("ACC FEATURE PROFILE COMPLETE")
    print("=" * 70)

    print(
        profile_df.to_string()
    )

    print(
        f"\nSaved to:\n{output_file}"
    )


if __name__ == "__main__":
    main()
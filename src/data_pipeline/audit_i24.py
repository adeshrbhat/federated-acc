from pathlib import Path
import json
import pandas as pd


# ============================================================
# I-24 DATASET AUDIT
# ============================================================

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


def clean_column_names(columns):
    """Standardize column names."""

    cleaned = []

    for i, column in enumerate(columns):

        name = str(column).strip()

        if name == "" or name.lower().startswith("unnamed"):
            name = f"unnamed_column_{i}"

        cleaned.append(name)

    return cleaned


def audit_file(file_path):
    """Read and audit one CSV file."""

    result = {
        "file": str(file_path.relative_to(DATASET_ROOT)),
        "absolute_path": str(file_path),
        "status": "OK",
        "rows": 0,
        "columns": 0,
        "duplicate_rows": 0,
        "missing_cells": 0,
        "missing_percentage": 0.0,
        "column_names": [],
        "error": ""
    }

    try:

        df = pd.read_csv(file_path)

        df.columns = clean_column_names(df.columns)

        result["rows"] = len(df)
        result["columns"] = len(df.columns)

        result["duplicate_rows"] = int(
            df.duplicated().sum()
        )

        result["missing_cells"] = int(
            df.isna().sum().sum()
        )

        total_cells = df.shape[0] * df.shape[1]

        if total_cells > 0:

            result["missing_percentage"] = round(
                result["missing_cells"]
                / total_cells
                * 100,
                4
            )

        result["column_names"] = list(df.columns)

        return result

    except Exception as exc:

        result["status"] = "ERROR"
        result["error"] = str(exc)

        return result


def main():

    print("=" * 70)
    print("I-24 DATASET AUDIT")
    print("=" * 70)

    print("\nDataset location:")
    print(DATASET_ROOT)

    if not DATASET_ROOT.exists():

        raise FileNotFoundError(
            f"Dataset directory does not exist:\n{DATASET_ROOT}"
        )

    csv_files = sorted(
        DATASET_ROOT.rglob("*.csv")
    )

    print(
        f"\nCSV files discovered: {len(csv_files)}"
    )

    if not csv_files:

        raise RuntimeError(
            "No CSV files were found."
        )

    results = []

    # --------------------------------------------------------
    # Read every CSV
    # --------------------------------------------------------

    for index, file_path in enumerate(
        csv_files,
        start=1
    ):

        print(
            f"[{index:03d}/{len(csv_files):03d}] "
            f"{file_path.relative_to(DATASET_ROOT)}"
        )

        result = audit_file(file_path)

        results.append(result)

    # --------------------------------------------------------
    # Separate successful and failed files
    # --------------------------------------------------------

    successful = [
        result
        for result in results
        if result["status"] == "OK"
    ]

    failed = [
        result
        for result in results
        if result["status"] == "ERROR"
    ]

    # --------------------------------------------------------
    # Schema analysis
    # --------------------------------------------------------

    schemas = {}

    for result in successful:

        column_names = result.get(
            "column_names",
            []
        )

        # column_names is normally a list.
        # This also safely handles a string if one appears.

        if isinstance(column_names, list):

            schema = tuple(column_names)

        else:

            schema = tuple(
                str(column_names).split(" | ")
            )

        schema_key = " | ".join(schema)

        if schema_key not in schemas:

            schemas[schema_key] = 0

        schemas[schema_key] += 1

    # --------------------------------------------------------
    # Global statistics
    # --------------------------------------------------------

    total_rows = sum(
        result["rows"]
        for result in successful
    )

    total_missing = sum(
        result["missing_cells"]
        for result in successful
    )

    total_duplicates = sum(
        result["duplicate_rows"]
        for result in successful
    )

    statistics = {

        "dataset": "I-24",

        "dataset_root": str(
            DATASET_ROOT
        ),

        "csv_files_found": len(
            csv_files
        ),

        "files_successfully_read": len(
            successful
        ),

        "files_with_errors": len(
            failed
        ),

        "total_rows": total_rows,

        "total_missing_cells": total_missing,

        "total_duplicate_rows": total_duplicates,

        "unique_schemas": len(
            schemas
        ),

        "schema_distribution": schemas,

        "error_files": [
            {
                "file": result["file"],
                "error": result["error"]
            }
            for result in failed
        ]
    }

    # --------------------------------------------------------
    # Save audit CSV
    # --------------------------------------------------------

    audit_df = pd.DataFrame(results)

    if "column_names" in audit_df.columns:

        audit_df["column_names"] = (
            audit_df["column_names"]
            .apply(
                lambda x:
                " | ".join(x)
                if isinstance(x, list)
                else str(x)
            )
        )

    audit_csv = (
        OUTPUT_DIR
        / "dataset_audit.csv"
    )

    audit_df.to_csv(
        audit_csv,
        index=False
    )

    # --------------------------------------------------------
    # Save JSON statistics
    # --------------------------------------------------------

    statistics_json = (
        OUTPUT_DIR
        / "dataset_statistics.json"
    )

    with open(
        statistics_json,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            statistics,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Final console report
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("AUDIT COMPLETE")
    print("=" * 70)

    print(
        f"CSV files found       : "
        f"{len(csv_files)}"
    )

    print(
        f"Successfully read     : "
        f"{len(successful)}"
    )

    print(
        f"Files with errors     : "
        f"{len(failed)}"
    )

    print(
        f"Total rows            : "
        f"{total_rows:,}"
    )

    print(
        f"Missing cells         : "
        f"{total_missing:,}"
    )

    print(
        f"Duplicate rows        : "
        f"{total_duplicates:,}"
    )

    print(
        f"Unique schemas        : "
        f"{len(schemas)}"
    )

    print("\nOutput files:")

    print(
        f"  {audit_csv}"
    )

    print(
        f"  {statistics_json}"
    )

    # --------------------------------------------------------
    # Errors
    # --------------------------------------------------------

    if failed:

        print(
            "\nWARNING: Some files could not "
            "be read."
        )

        for result in failed:

            print(
                f"  - {result['file']}: "
                f"{result['error']}"
            )

    # --------------------------------------------------------
    # Schema distribution
    # --------------------------------------------------------

    print("\nSchema distribution:")

    for schema, count in schemas.items():

        print(
            f"\nFiles: {count}"
        )

        print(schema)


if __name__ == "__main__":

    main()
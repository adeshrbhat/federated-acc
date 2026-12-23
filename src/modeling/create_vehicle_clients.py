"""
Simulated Vehicle Client Partitioning for Federated ACC Training

Purpose
-------
Create research-grade simulated vehicle clients from the ACC-ready I-24
dataset without claiming that source files are individual vehicles.

Method
------
The preprocessed dataset contains chronologically ordered observations from
multiple source files. Each source file is treated as a source trajectory/data
unit, not as a vehicle identity.

To simulate a connected-vehicle federation:
1. Keep the existing train/validation/test split boundaries.
2. Assign source files deterministically to client IDs using a seeded,
   stratified round-robin assignment.
3. Keep every row from a source file in exactly one client.
4. Preserve chronological order inside each source file.
5. Save client-specific train/validation/test CSV files.
6. Produce a manifest and statistical summary for reproducibility.

No raw dataset is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "acc_ready_dataset.csv"
CLIENTS_DIR = PROJECT_ROOT / "data" / "clients"
MANIFEST_PATH = CLIENTS_DIR / "client_manifest.json"
SUMMARY_PATH = CLIENTS_DIR / "client_partition_summary.csv"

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

REQUIRED_COLUMNS = FEATURES + [
    TARGET,
    "split",
    "source_file",
    "source_row",
    "Time",
    "target_time",
    "target_dt",
]

RANDOM_SEED = 42


def stable_int(value: str) -> int:
    """Return a deterministic integer hash independent of Python hash randomization."""
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create simulated vehicle clients from ACC-ready data."
    )
    parser.add_argument(
        "--clients",
        type=int,
        default=10,
        help="Number of simulated vehicle clients (default: 10).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the existing generated client partition.",
    )
    return parser.parse_args()


def validate_source_dataset(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df[REQUIRED_COLUMNS].isna().any().any():
        bad = df[REQUIRED_COLUMNS].isna().sum()
        bad = bad[bad > 0]
        raise ValueError(f"Missing values found in required columns:\n{bad}")

    expected_splits = {"train", "validation", "test"}
    actual_splits = set(df["split"].unique())
    if actual_splits != expected_splits:
        raise ValueError(
            f"Expected splits {expected_splits}, found {actual_splits}"
        )

    if df.duplicated().any():
        raise ValueError("Duplicate rows found in ACC-ready dataset.")

    # Verify each source file is associated with only one chronological stream.
    for source_file, group in df.groupby("source_file", sort=False):
        times = group["Time"].to_numpy()
        if len(times) > 1 and np.any(np.diff(times) < 0):
            raise ValueError(
                f"Temporal ordering violation in source file: {source_file}"
            )


def assign_clients(source_files: list[str], n_clients: int) -> dict[str, str]:
    """
    Deterministically distribute source files across simulated clients.

    Round-robin assignment is used after deterministic shuffling. This keeps
    client sample counts reasonably balanced while retaining source-file
    locality. The source files are NOT interpreted as vehicle identities.
    """
    ordered = sorted(source_files, key=stable_int)
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(ordered)

    mapping = {}
    for index, source_file in enumerate(ordered):
        client_id = f"client_{(index % n_clients) + 1:02d}"
        mapping[source_file] = client_id

    return mapping


def summarize_client(
    client_df: pd.DataFrame,
    client_id: str,
) -> dict:
    result = {
        "client_id": client_id,
        "source_files": int(client_df["source_file"].nunique()),
        "total_rows": int(len(client_df)),
    }

    for split_name in ["train", "validation", "test"]:
        subset = client_df[client_df["split"] == split_name]
        result[f"{split_name}_rows"] = int(len(subset))
        result[f"{split_name}_source_files"] = int(
            subset["source_file"].nunique()
        )

    # Feature distribution summaries help demonstrate that clients are
    # simulated data silos rather than identical copies.
    for feature in ["Velocity", "Acceleration", "SpaceGap", TARGET]:
        values = client_df[feature].to_numpy(dtype=np.float64)
        result[f"{feature}_mean"] = float(np.mean(values))
        result[f"{feature}_std"] = float(np.std(values))

    return result


def main() -> None:
    args = parse_args()

    if args.clients < 2:
        raise ValueError("--clients must be at least 2.")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    if CLIENTS_DIR.exists() and any(CLIENTS_DIR.iterdir()) and not args.force:
        raise FileExistsError(
            f"{CLIENTS_DIR} already contains files. "
            "Use --force only if you intentionally want to regenerate it."
        )

    CLIENTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("SIMULATED VEHICLE CLIENT PARTITIONING")
    print("=" * 72)
    print(f"Dataset: {DATA_PATH}")
    print(f"Number of simulated clients: {args.clients}")
    print(f"Random seed: {RANDOM_SEED}")

    print("\nLoading required columns...")
    df = pd.read_csv(
        DATA_PATH,
        usecols=REQUIRED_COLUMNS,
        low_memory=False,
    )

    validate_source_dataset(df)

    source_files = sorted(df["source_file"].unique().tolist())

    if len(source_files) < args.clients:
        raise ValueError(
            f"Only {len(source_files)} source files are available, "
            f"but {args.clients} clients were requested."
        )

    mapping = assign_clients(source_files, args.clients)

    df["client_id"] = df["source_file"].map(mapping)

    if df["client_id"].isna().any():
        raise RuntimeError("Some rows were not assigned to a client.")

    # Ensure source-file locality: a source file must belong to exactly one
    # client. This is critical for preventing the same source trajectory from
    # appearing in multiple simulated clients.
    source_client_counts = (
        df.groupby("source_file")["client_id"].nunique()
    )

    if (source_client_counts != 1).any():
        raise RuntimeError(
            "A source file was assigned to more than one client."
        )

    # Clean generated output directory if --force was explicitly supplied.
    if args.force:
        for item in CLIENTS_DIR.iterdir():
            if item.is_file():
                item.unlink()
            elif item.is_dir():
                import shutil
                shutil.rmtree(item)

    manifest_clients = []
    summary_rows = []

    for client_number in range(1, args.clients + 1):
        client_id = f"client_{client_number:02d}"
        client_df = df[df["client_id"] == client_id].copy()

        # Preserve original chronological ordering within each source file.
        client_df = client_df.sort_values(
            ["source_file", "Time", "source_row"],
            kind="stable",
        )

        client_dir = CLIENTS_DIR / client_id
        client_dir.mkdir(parents=True, exist_ok=True)

        source_files_for_client = sorted(
            client_df["source_file"].unique().tolist()
        )

        split_counts = {}

        for split_name in ["train", "validation", "test"]:
            split_df = client_df[client_df["split"] == split_name].copy()

            # client_id is metadata for the federated layer, not a model input.
            split_df = split_df.drop(columns=["client_id"])

            output_path = client_dir / f"{split_name}.csv"
            split_df.to_csv(output_path, index=False)

            split_counts[split_name] = int(len(split_df))

        summary = summarize_client(client_df, client_id)
        summary_rows.append(summary)

        manifest_clients.append(
            {
                "client_id": client_id,
                "simulation_role": "simulated_vehicle_client",
                "source_file_count": len(source_files_for_client),
                "source_files": source_files_for_client,
                "row_counts": split_counts,
                "data_policy": (
                    "Raw rows remain local to this simulated client. "
                    "Only model parameters/updates will be shared in FL."
                ),
            }
        )

        print(
            f"{client_id}: "
            f"{len(source_files_for_client)} source files, "
            f"{len(client_df):,} rows "
            f"(train={split_counts['train']:,}, "
            f"val={split_counts['validation']:,}, "
            f"test={split_counts['test']:,})"
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("client_id")
    summary_df.to_csv(SUMMARY_PATH, index=False)
    save_client_scaler(df)

    manifest = {
        "project": (
            "Cloud Assisted Federated Deep Neural Network Training Framework "
            "for Adaptive Cruise Control Optimization in Connected Vehicle "
            "Ecosystems"
        ),
        "stage": "simulated_vehicle_client_partitioning",
        "method": (
            "Source-file-local deterministic partitioning. Source files are "
            "data units for simulation and are NOT claimed to represent "
            "individual real-world vehicles."
        ),
        "source_dataset": str(DATA_PATH),
        "number_of_clients": args.clients,
        "random_seed": RANDOM_SEED,
        "features": FEATURES,
        "target": TARGET,
        "split_policy": (
            "Existing chronological train/validation/test labels are retained "
            "exactly; no rows are reassigned between temporal splits."
        ),
        "federated_privacy_simulation": (
            "Client CSV files represent local vehicle data silos. The "
            "federated stage must exchange model weights/updates rather than "
            "raw client rows."
        ),
        "clients": manifest_clients,
    }

    with MANIFEST_PATH.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    # Global conservation checks.
    generated_rows = 0
    for client_id in summary_df["client_id"]:
        generated_rows += int(
            summary_df.loc[
                summary_df["client_id"] == client_id,
                "total_rows",
            ].iloc[0]
        )

    if generated_rows != len(df):
        raise RuntimeError(
            f"Row conservation failed: source={len(df):,}, "
            f"clients={generated_rows:,}"
        )

    generated_source_files = sum(
        int(summary_df.loc[i, "source_files"])
        for i in summary_df.index
    )

    if generated_source_files != len(source_files):
        raise RuntimeError(
            f"Source-file conservation failed: source={len(source_files)}, "
            f"clients={generated_source_files}"
        )

    print("\n" + "=" * 72)
    print("PARTITIONING COMPLETE")
    print("=" * 72)
    print(f"Source rows:         {len(df):,}")
    print(f"Generated client rows: {generated_rows:,}")
    print(f"Source files:        {len(source_files)}")
    print(f"Client directories:  {args.clients}")
    print("\nArtifacts:")
    print(f"  {MANIFEST_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  {SUMMARY_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  {CLIENTS_DIR.relative_to(PROJECT_ROOT)}\\client_XX\\*.csv")
    print("\nValidation:")
    print("  Row conservation:       PASS")
    print("  Source-file locality:   PASS")
    print("  Temporal ordering:      PASS")
    print("  Existing splits kept:   PASS")
    print("\nNEXT STAGE:")
    print(
        "Implement the Flower client/server layer using these simulated "
        "vehicle data silos."
    )


def save_client_scaler(df):
    import joblib
    from sklearn.preprocessing import StandardScaler

    train = df.loc[df["split"] == "train", FEATURES].to_numpy()
    joblib.dump(StandardScaler().fit(train), CLIENTS_DIR / "acc_feature_scaler.joblib")


if __name__ == "__main__":
    main()

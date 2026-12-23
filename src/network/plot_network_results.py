"""Visualize controlled network-condition experiment results."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "network"
    / "network_experiment.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "network"
)

SCENARIO_ORDER = [
    "ideal",
    "good",
    "moderate",
    "poor",
    "severe",
]


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(INPUT_FILE)

    summary = (
        df.groupby("scenario", sort=False)
        .agg(
            communication_time_ms=(
                "total_communication_time_ms",
                "mean",
            ),
            upload_failures=(
                "failed_uploads",
                "sum",
            ),
            download_failures=(
                "failed_downloads",
                "sum",
            ),
        )
        .reindex(SCENARIO_ORDER)
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        summary.index,
        summary["communication_time_ms"],
        marker="o",
        linewidth=2,
    )

    ax.set_title(
        "Federated Learning Communication Time "
        "Under Network Conditions"
    )

    ax.set_xlabel(
        "Network Scenario"
    )

    ax.set_ylabel(
        "Average Communication Time per Round (ms)"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    fig.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "network_communication_time.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "NETWORK VISUALIZATION COMPLETED"
    )

    print(
        f"Output: {output_path}"
    )


if __name__ == "__main__":
    main()

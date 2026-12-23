from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "cloud"
)


CSV_PATH = (
    RESULTS_DIR
    / "cloud_experiment.csv"
)


def load_results() -> list[dict]:

    with CSV_PATH.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:

        return list(
            csv.DictReader(handle)
        )


def summarize_results(
    rows: list[dict],
) -> dict:

    scenarios = sorted(
        {
            row["scenario"]
            for row in rows
        }
    )

    summary = {}

    for scenario in scenarios:

        scenario_rows = [
            row
            for row in rows
            if row["scenario"] == scenario
        ]

        round_times = [
            float(
                row["total_round_time_ms"]
            )
            for row in scenario_rows
        ]

        successful = sum(
            int(
                row["successful_updates"]
            )
            for row in scenario_rows
        )

        failed = sum(
            int(
                row["failed_updates"]
            )
            for row in scenario_rows
        )

        total_updates = (
            successful + failed
        )

        success_rate = (
            successful / total_updates * 100
            if total_updates
            else 0.0
        )

        summary[scenario] = {
            "rounds": len(
                scenario_rows
            ),
            "average_round_time_ms": mean(
                round_times
            ),
            "minimum_round_time_ms": min(
                round_times
            ),
            "maximum_round_time_ms": max(
                round_times
            ),
            "successful_updates": successful,
            "failed_updates": failed,
            "success_rate_percent": (
                success_rate
            ),
            "network_latency_ms": float(
                scenario_rows[0][
                    "network_latency_ms"
                ]
            ),
            "bandwidth_mbps": float(
                scenario_rows[0][
                    "bandwidth_mbps"
                ]
            ),
            "configured_packet_loss_probability": float(
                scenario_rows[0][
                    "configured_packet_loss_probability"
                ]
            ),
        }

    return summary


def save_summary(
    summary: dict,
) -> Path:

    output = (
        RESULTS_DIR
        / "cloud_analysis_summary.json"
    )

    output.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    return output


def plot_latency(
    summary: dict,
) -> Path:

    scenarios = list(
        summary.keys()
    )

    values = [
        summary[name][
            "average_round_time_ms"
        ]
        for name in scenarios
    ]

    plt.figure(
        figsize=(10, 6)
    )

    plt.bar(
        scenarios,
        values,
    )

    plt.xlabel(
        "Network Scenario"
    )

    plt.ylabel(
        "Average Round Time (ms)"
    )

    plt.title(
        "Cloud-Assisted FL Round Latency"
    )

    plt.tight_layout()

    output = (
        RESULTS_DIR
        / "cloud_latency.png"
    )

    plt.savefig(
        output,
        dpi=200,
    )

    plt.close()

    return output


def plot_success_rate(
    summary: dict,
) -> Path:

    scenarios = list(
        summary.keys()
    )

    values = [
        summary[name][
            "success_rate_percent"
        ]
        for name in scenarios
    ]

    plt.figure(
        figsize=(10, 6)
    )

    plt.bar(
        scenarios,
        values,
    )

    plt.xlabel(
        "Network Scenario"
    )

    plt.ylabel(
        "Successful Update Rate (%)"
    )

    plt.title(
        "Cloud-Assisted FL Update Success Rate"
    )

    plt.ylim(
        0,
        105,
    )

    plt.tight_layout()

    output = (
        RESULTS_DIR
        / "cloud_success_rate.png"
    )

    plt.savefig(
        output,
        dpi=200,
    )

    plt.close()

    return output


def plot_scenario_comparison(
    summary: dict,
) -> Path:

    scenarios = list(
        summary.keys()
    )

    latency = [
        summary[name][
            "average_round_time_ms"
        ]
        for name in scenarios
    ]

    success = [
        summary[name][
            "success_rate_percent"
        ]
        for name in scenarios
    ]

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    axis.plot(
        scenarios,
        latency,
        marker="o",
        label="Average Round Time (ms)",
    )

    axis.set_xlabel(
        "Network Scenario"
    )

    axis.set_ylabel(
        "Average Round Time (ms)"
    )

    axis.set_title(
        "Cloud Infrastructure Scenario Comparison"
    )

    axis2 = axis.twinx()

    axis2.plot(
        scenarios,
        success,
        marker="s",
        label="Success Rate (%)",
    )

    axis2.set_ylabel(
        "Successful Update Rate (%)"
    )

    figure.tight_layout()

    output = (
        RESULTS_DIR
        / "cloud_scenario_comparison.png"
    )

    figure.savefig(
        output,
        dpi=200,
    )

    plt.close(
        figure
    )

    return output


def main() -> None:

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Cloud result file not found: "
            f"{CSV_PATH}"
        )

    rows = load_results()

    if not rows:
        raise ValueError(
            "Cloud experiment CSV is empty."
        )

    summary = summarize_results(
        rows
    )

    summary_path = save_summary(
        summary
    )

    latency_path = plot_latency(
        summary
    )

    success_path = plot_success_rate(
        summary
    )

    comparison_path = (
        plot_scenario_comparison(
            summary
        )
    )

    print()
    print("=" * 70)
    print(
        "CLOUD RESULTS ANALYSIS"
    )
    print("=" * 70)

    for scenario, values in summary.items():

        print(
            f"{scenario:10s} | "
            f"latency = "
            f"{values['average_round_time_ms']:.2f} ms | "
            f"success = "
            f"{values['success_rate_percent']:.2f}%"
        )

    print("=" * 70)

    print(
        f"Summary:    {summary_path}"
    )

    print(
        f"Latency:    {latency_path}"
    )

    print(
        f"Success:    {success_path}"
    )

    print(
        f"Comparison: {comparison_path}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
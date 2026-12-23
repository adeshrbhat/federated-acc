from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics
import sys

PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cloud.cloud_simulator import (
    CloudInfrastructureSimulator,
)


RESULTS_DIR = PROJECT_ROOT / "results" / "cloud"


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(rows[0].keys())

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def main() -> None:

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    simulator = CloudInfrastructureSimulator(
        expected_clients=10,
        rounds=5,
        model_size_bytes=45572,
        seed=42,
    )

    rows = simulator.run(
        secure_aggregation=True,
        dp_enabled=False,
    )

    csv_path = RESULTS_DIR / "cloud_experiment.csv"

    write_csv(
        rows,
        csv_path,
    )

    scenario_summary = {}

    scenarios = sorted(
        {
            row["scenario"]
            for row in rows
        }
    )

    for scenario in scenarios:

        scenario_rows = [
            row
            for row in rows
            if row["scenario"] == scenario
        ]

        round_times = [
            row["total_round_time_ms"]
            for row in scenario_rows
        ]

        failed_updates = sum(
            row["failed_updates"]
            for row in scenario_rows
        )

        successful_updates = sum(
            row["successful_updates"]
            for row in scenario_rows
        )

        scenario_summary[scenario] = {
            "rounds": len(scenario_rows),
            "average_round_time_ms": statistics.mean(
                round_times
            ),
            "minimum_round_time_ms": min(
                round_times
            ),
            "maximum_round_time_ms": max(
                round_times
            ),
            "successful_updates": successful_updates,
            "failed_updates": failed_updates,
            "total_simulated_time_ms": sum(
                round_times
            ),
        }

    summary = {
        "experiment": "Cloud-Assisted Federated Infrastructure Simulation",
        "project_root": str(PROJECT_ROOT),
        "expected_clients": 10,
        "simulated_clients": 10,
        "rounds": 5,
        "model_size_bytes": 45572,
        "secure_aggregation": True,
        "dp_enabled": False,
        "seed": 42,
        "scenario_summary": scenario_summary,
        "academic_boundary": (
            "Analytical cloud/network simulation only; "
            "not a physical network or production cloud deployment."
        ),
    }

    summary_path = (
        RESULTS_DIR /
        "cloud_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 70)
    print("CLOUD-ASSISTED INFRASTRUCTURE SIMULATION")
    print("=" * 70)

    for scenario, values in scenario_summary.items():

        print(
            f"{scenario:10s} | "
            f"avg round = "
            f"{values['average_round_time_ms']:.2f} ms | "
            f"successful = "
            f"{values['successful_updates']:3d} | "
            f"failed = "
            f"{values['failed_updates']:3d}"
        )

    print("=" * 70)
    print(f"CSV:     {csv_path}")
    print(f"Summary: {summary_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
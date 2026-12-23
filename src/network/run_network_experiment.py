"""
Run controlled network-condition experiments for federated ACC.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Resolve project root:
# major project/
# ├── src/
# │   └── network/
# │       └── this file
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.network import NetworkSimulator
from src.network.network_scenarios import NETWORK_SCENARIOS


OUTPUT_DIR = PROJECT_ROOT / "results" / "network"

MODEL_PAYLOAD_BYTES = 45_572
NUM_CLIENTS = 10
NUM_ROUNDS = 5


def run_experiment() -> list[dict[str, float | int | str]]:
    """Run every predefined network scenario."""

    records = []

    for scenario_name, config in NETWORK_SCENARIOS.items():

        simulator = NetworkSimulator(config)

        for round_number in range(1, NUM_ROUNDS + 1):

            result = simulator.simulate_round(
                num_clients=NUM_CLIENTS,
                payload_bytes=MODEL_PAYLOAD_BYTES,
            )

            records.append(
                {
                    "scenario": scenario_name,
                    "round": round_number,
                    "num_clients": NUM_CLIENTS,
                    "latency_config_ms": config.latency_ms,
                    "jitter_config_ms": config.jitter_ms,
                    "packet_loss_config": config.packet_loss_rate,
                    "bandwidth_config_mbps": config.bandwidth_mbps,
                    "payload_bytes_per_transfer": MODEL_PAYLOAD_BYTES,
                    "total_upload_bytes": result["total_upload_bytes"],
                    "total_download_bytes": result["total_download_bytes"],
                    "total_communication_bytes": result[
                        "total_communication_bytes"
                    ],
                    "successful_uploads": result[
                        "successful_uploads"
                    ],
                    "failed_uploads": result["failed_uploads"],
                    "successful_downloads": result[
                        "successful_downloads"
                    ],
                    "failed_downloads": result[
                        "failed_downloads"
                    ],
                    "average_upload_latency_ms": result[
                        "average_upload_latency_ms"
                    ],
                    "average_download_latency_ms": result[
                        "average_download_latency_ms"
                    ],
                    "upload_time_ms": result["upload_time_ms"],
                    "download_time_ms": result["download_time_ms"],
                    "total_communication_time_ms": result[
                        "total_communication_time_ms"
                    ],
                }
            )

    return records


def build_summary(
    records: list[dict[str, float | int | str]],
) -> list[dict[str, object]]:

    df_records = records

    summaries = []

    for scenario_name in NETWORK_SCENARIOS:

        rows = [
            row
            for row in df_records
            if row["scenario"] == scenario_name
        ]

        total_upload_attempts = (
            NUM_CLIENTS * len(rows)
        )

        total_download_attempts = total_upload_attempts

        total_upload_failures = sum(
            int(row["failed_uploads"])
            for row in rows
        )

        total_download_failures = sum(
            int(row["failed_downloads"])
            for row in rows
        )

        total_bytes = sum(
            int(row["total_communication_bytes"])
            for row in rows
        )

        total_time = sum(
            float(row["total_communication_time_ms"])
            for row in rows
        )

        summaries.append(
            {
                "scenario": scenario_name,
                "latency_ms": NETWORK_SCENARIOS[
                    scenario_name
                ].latency_ms,
                "jitter_ms": NETWORK_SCENARIOS[
                    scenario_name
                ].jitter_ms,
                "packet_loss_rate": NETWORK_SCENARIOS[
                    scenario_name
                ].packet_loss_rate,
                "bandwidth_mbps": NETWORK_SCENARIOS[
                    scenario_name
                ].bandwidth_mbps,
                "rounds": len(rows),
                "clients_per_round": NUM_CLIENTS,
                "total_communication_bytes": total_bytes,
                "total_communication_mb": (
                    total_bytes / (1024 * 1024)
                ),
                "average_round_communication_time_ms": (
                    total_time / len(rows)
                ),
                "total_communication_time_ms": total_time,
                "upload_failure_rate": (
                    total_upload_failures
                    / total_upload_attempts
                ),
                "download_failure_rate": (
                    total_download_failures
                    / total_download_attempts
                ),
                "total_failed_transmissions": (
                    total_upload_failures
                    + total_download_failures
                ),
            }
        )

    return summaries


def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = run_experiment()

    import pandas as pd

    df = pd.DataFrame(records)

    csv_path = (
        OUTPUT_DIR / "network_experiment.csv"
    )

    summary_path = (
        OUTPUT_DIR / "network_experiment_summary.json"
    )

    df.to_csv(
        csv_path,
        index=False,
    )

    summaries = build_summary(records)

    summary = {
        "experiment": (
            "Controlled federated-learning network "
            "condition simulation"
        ),
        "model_payload_bytes": MODEL_PAYLOAD_BYTES,
        "num_clients": NUM_CLIENTS,
        "num_rounds_per_scenario": NUM_ROUNDS,
        "scenarios": summaries,
        "interpretation_note": (
            "Communication values are analytical estimates "
            "based on model payload size, configured bandwidth, "
            "latency, jitter, and packet-loss probability. "
            "They are not measurements of physical vehicle "
            "network traffic."
        ),
    }

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
        )

    print("NETWORK EXPERIMENT COMPLETED")
    print(
        f"Clients per round: {NUM_CLIENTS}"
    )
    print(
        f"Rounds per scenario: {NUM_ROUNDS}"
    )
    print(
        f"Model payload: {MODEL_PAYLOAD_BYTES:,} bytes"
    )
    print(f"CSV: {csv_path}")
    print(f"JSON: {summary_path}")

    print()
    print("SCENARIO SUMMARY")

    for item in summaries:

        print(
            f"{item['scenario']:>8} | "
            f"latency={item['latency_ms']:>6.1f} ms | "
            f"bandwidth={item['bandwidth_mbps']:>6.1f} Mbps | "
            f"upload failure="
            f"{item['upload_failure_rate']:.2%} | "
            f"download failure="
            f"{item['download_failure_rate']:.2%} | "
            f"avg round time="
            f"{item['average_round_communication_time_ms']:.2f} ms"
        )


if __name__ == "__main__":
    main()

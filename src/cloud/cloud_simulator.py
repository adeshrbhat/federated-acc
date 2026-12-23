from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random

from .cloud_coordinator import CloudCoordinator


@dataclass(frozen=True)
class CloudScenario:
    name: str
    network_latency_ms: float
    bandwidth_mbps: float
    packet_loss_probability: float


SCENARIOS = [
    CloudScenario(
        name="ideal",
        network_latency_ms=10.0,
        bandwidth_mbps=100.0,
        packet_loss_probability=0.00,
    ),
    CloudScenario(
        name="good",
        network_latency_ms=30.0,
        bandwidth_mbps=50.0,
        packet_loss_probability=0.01,
    ),
    CloudScenario(
        name="moderate",
        network_latency_ms=50.0,
        bandwidth_mbps=10.0,
        packet_loss_probability=0.02,
    ),
    CloudScenario(
        name="poor",
        network_latency_ms=100.0,
        bandwidth_mbps=5.0,
        packet_loss_probability=0.05,
    ),
    CloudScenario(
        name="severe",
        network_latency_ms=200.0,
        bandwidth_mbps=1.0,
        packet_loss_probability=0.10,
    ),
]


class CloudInfrastructureSimulator:
    """
    Simulates cloud-assisted federated-learning infrastructure.

    Timing values are analytical estimates based on configured
    scenario parameters.

    This is not a physical network measurement and does not
    represent a production cloud deployment.
    """

    def __init__(
        self,
        expected_clients: int = 10,
        rounds: int = 5,
        model_size_bytes: int = 45572,
        seed: int = 42,
    ) -> None:

        if expected_clients < 2:
            raise ValueError(
                "expected_clients must be >= 2"
            )

        if rounds < 1:
            raise ValueError(
                "rounds must be >= 1"
            )

        if model_size_bytes <= 0:
            raise ValueError(
                "model_size_bytes must be positive"
            )

        self.expected_clients = expected_clients
        self.rounds = rounds
        self.model_size_bytes = model_size_bytes
        self.seed = seed

    @staticmethod
    def transmission_time_ms(
        payload_bytes: int,
        bandwidth_mbps: float,
    ) -> float:

        if payload_bytes <= 0:
            raise ValueError(
                "payload_bytes must be positive"
            )

        if bandwidth_mbps <= 0:
            raise ValueError(
                "bandwidth_mbps must be positive"
            )

        bits = payload_bytes * 8

        return (
            bits
            / (bandwidth_mbps * 1_000_000)
            * 1000
        )

    def _scenario_seed(
        self,
        scenario_name: str,
    ) -> int:

        digest = hashlib.sha256(
            scenario_name.encode("utf-8")
        ).hexdigest()

        scenario_seed = int(
            digest[:8],
            16,
        )

        return self.seed + scenario_seed

    def simulate_scenario(
        self,
        scenario: CloudScenario,
        secure_aggregation: bool = True,
        dp_enabled: bool = False,
    ) -> list[dict]:

        rng = random.Random(
            self._scenario_seed(
                scenario.name
            )
        )

        coordinator = CloudCoordinator(
            expected_clients=self.expected_clients,
            model_size_bytes=self.model_size_bytes,
        )

        coordinator.register_all_clients()

        records: list[dict] = []

        for round_number in range(
            1,
            self.rounds + 1,
        ):

            participating = (
                self.expected_clients
            )

            failed = sum(
                1
                for _ in range(participating)
                if (
                    rng.random()
                    < scenario.packet_loss_probability
                )
            )

            successful = (
                participating - failed
            )

            upload_transfer_ms = (
                self.transmission_time_ms(
                    self.model_size_bytes,
                    scenario.bandwidth_mbps,
                )
            )

            download_transfer_ms = (
                self.transmission_time_ms(
                    self.model_size_bytes,
                    scenario.bandwidth_mbps,
                )
            )

            upload_time_ms = (
                scenario.network_latency_ms
                + upload_transfer_ms
            )

            download_time_ms = (
                scenario.network_latency_ms
                + download_transfer_ms
            )

            client_training_time_ms = (
                80.0
                + 5.0
                * math.log2(
                    self.expected_clients + 1
                )
            )

            aggregation_time_ms = (
                15.0
                + 0.75
                * self.expected_clients
            )

            if secure_aggregation:
                aggregation_time_ms += (
                    2.0
                    * self.expected_clients
                )

            if dp_enabled:
                aggregation_time_ms += 5.0

            if successful == participating:
                aggregation_status = "PASS"
            else:
                aggregation_status = (
                    "PARTIAL_FAILURE"
                )

            record = coordinator.record_round(
                round_number=round_number,
                participating_clients=participating,
                successful_updates=successful,
                failed_updates=failed,
                client_training_time_ms=(
                    client_training_time_ms
                ),
                upload_time_ms=upload_time_ms,
                aggregation_time_ms=(
                    aggregation_time_ms
                ),
                download_time_ms=download_time_ms,
                secure_aggregation=(
                    secure_aggregation
                ),
                dp_enabled=dp_enabled,
                aggregation_status=(
                    aggregation_status
                ),
            )

            row = record.to_dict()

            row["scenario"] = (
                scenario.name
            )

            row["network_latency_ms"] = (
                scenario.network_latency_ms
            )

            row["bandwidth_mbps"] = (
                scenario.bandwidth_mbps
            )

            row[
                "configured_packet_loss_probability"
            ] = (
                scenario.packet_loss_probability
            )

            records.append(row)

        return records

    def run(
        self,
        secure_aggregation: bool = True,
        dp_enabled: bool = False,
    ) -> list[dict]:

        all_records: list[dict] = []

        for scenario in SCENARIOS:

            scenario_records = (
                self.simulate_scenario(
                    scenario=scenario,
                    secure_aggregation=(
                        secure_aggregation
                    ),
                    dp_enabled=dp_enabled,
                )
            )

            all_records.extend(
                scenario_records
            )

        return all_records


def save_json(
    data: dict,
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=2,
        ),
        encoding="utf-8",
    )
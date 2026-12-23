from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any


@dataclass
class ClientRegistration:
    client_id: int
    status: str
    registered_at: str
    data_local: bool = True


@dataclass
class CloudRoundRecord:
    round_number: int
    expected_clients: int
    participating_clients: int
    successful_updates: int
    failed_updates: int

    client_training_time_ms: float
    upload_time_ms: float
    aggregation_time_ms: float
    download_time_ms: float

    total_round_time_ms: float
    model_size_bytes: int

    secure_aggregation: bool
    dp_enabled: bool

    aggregation_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CloudCoordinator:
    """
    Cloud-assisted federated-learning infrastructure simulator.

    This component models cloud-side orchestration and timing.
    It does not represent a real cloud deployment or physical network.
    """

    def __init__(
        self,
        expected_clients: int = 10,
        model_size_bytes: int = 45572,
    ) -> None:
        if expected_clients < 2:
            raise ValueError("expected_clients must be at least 2")

        if model_size_bytes <= 0:
            raise ValueError("model_size_bytes must be positive")

        self.expected_clients = expected_clients
        self.model_size_bytes = model_size_bytes

        self.clients: dict[int, ClientRegistration] = {}
        self.rounds: list[CloudRoundRecord] = []

    def register_client(self, client_id: int) -> ClientRegistration:
        if not 0 <= client_id < self.expected_clients:
            raise ValueError(
                f"client_id must be between 0 and "
                f"{self.expected_clients - 1}"
            )

        if client_id in self.clients:
            raise ValueError(f"Client {client_id} already registered")

        registration = ClientRegistration(
            client_id=client_id,
            status="registered",
            registered_at=datetime.now(timezone.utc).isoformat(),
            data_local=True,
        )

        self.clients[client_id] = registration
        return registration

    def register_all_clients(self) -> list[ClientRegistration]:
        registrations = []

        for client_id in range(self.expected_clients):
            registrations.append(self.register_client(client_id))

        return registrations

    def validate_round_participation(
        self,
        participating_clients: int,
    ) -> bool:
        if participating_clients < 0:
            raise ValueError("participating_clients cannot be negative")

        return participating_clients == self.expected_clients

    def record_round(
        self,
        round_number: int,
        participating_clients: int,
        successful_updates: int,
        failed_updates: int,
        client_training_time_ms: float,
        upload_time_ms: float,
        aggregation_time_ms: float,
        download_time_ms: float,
        secure_aggregation: bool,
        dp_enabled: bool,
        aggregation_status: str,
    ) -> CloudRoundRecord:

        if round_number < 1:
            raise ValueError("round_number must be >= 1")

        if successful_updates < 0:
            raise ValueError("successful_updates cannot be negative")

        if failed_updates < 0:
            raise ValueError("failed_updates cannot be negative")

        if participating_clients < 0:
            raise ValueError("participating_clients cannot be negative")

        if (
            successful_updates + failed_updates
            > participating_clients
        ):
            raise ValueError(
                "successful_updates + failed_updates "
                "cannot exceed participating_clients"
            )

        times = [
            client_training_time_ms,
            upload_time_ms,
            aggregation_time_ms,
            download_time_ms,
        ]

        if any(value < 0 for value in times):
            raise ValueError("timing values cannot be negative")

        total_time = sum(times)

        record = CloudRoundRecord(
            round_number=round_number,
            expected_clients=self.expected_clients,
            participating_clients=participating_clients,
            successful_updates=successful_updates,
            failed_updates=failed_updates,
            client_training_time_ms=client_training_time_ms,
            upload_time_ms=upload_time_ms,
            aggregation_time_ms=aggregation_time_ms,
            download_time_ms=download_time_ms,
            total_round_time_ms=total_time,
            model_size_bytes=self.model_size_bytes,
            secure_aggregation=secure_aggregation,
            dp_enabled=dp_enabled,
            aggregation_status=aggregation_status,
        )

        self.rounds.append(record)

        return record

    def summary(self) -> dict[str, Any]:
        if not self.rounds:
            return {
                "expected_clients": self.expected_clients,
                "registered_clients": len(self.clients),
                "rounds": 0,
            }

        total_round_time = sum(
            record.total_round_time_ms
            for record in self.rounds
        )

        total_successful = sum(
            record.successful_updates
            for record in self.rounds
        )

        total_failed = sum(
            record.failed_updates
            for record in self.rounds
        )

        return {
            "expected_clients": self.expected_clients,
            "registered_clients": len(self.clients),
            "rounds": len(self.rounds),
            "total_successful_updates": total_successful,
            "total_failed_updates": total_failed,
            "average_round_time_ms": (
                total_round_time / len(self.rounds)
            ),
            "total_simulated_time_ms": total_round_time,
            "secure_aggregation_rounds": sum(
                record.secure_aggregation
                for record in self.rounds
            ),
            "dp_enabled_rounds": sum(
                record.dp_enabled
                for record in self.rounds
            ),
        }

    def export_rounds(self) -> list[dict[str, Any]]:
        return [
            record.to_dict()
            for record in self.rounds
        ]
"""
Controlled network simulation for the federated ACC project.

This module estimates communication delay, packet loss, bandwidth
transfer time, and jitter for federated-learning model exchanges.

It represents a logical/analytical network simulation. It does not
claim to measure physical CAN/DSRC/C-V2X/5G network traffic.
"""

from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass(frozen=True)
class NetworkConfig:
    """Configuration for a simulated communication link."""

    latency_ms: float = 50.0
    jitter_ms: float = 10.0
    packet_loss_rate: float = 0.02
    bandwidth_mbps: float = 10.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.latency_ms < 0:
            raise ValueError("latency_ms must be non-negative")

        if self.jitter_ms < 0:
            raise ValueError("jitter_ms must be non-negative")

        if not 0.0 <= self.packet_loss_rate <= 1.0:
            raise ValueError(
                "packet_loss_rate must be between 0.0 and 1.0"
            )

        if self.bandwidth_mbps <= 0:
            raise ValueError("bandwidth_mbps must be greater than zero")


@dataclass(frozen=True)
class TransmissionResult:
    """Result of one simulated model transmission."""

    payload_bytes: int
    successful: bool
    latency_ms: float
    transfer_time_ms: float
    total_time_ms: float


class NetworkSimulator:
    """
    Simulate network behavior for federated-learning communication.

    The simulator models:

    1. Base propagation/network latency.
    2. Random jitter.
    3. Bandwidth-dependent transfer time.
    4. Packet-loss probability.
    5. Reproducible randomness through a configurable seed.
    """

    def __init__(self, config: NetworkConfig | None = None) -> None:
        self.config = config or NetworkConfig()
        self._rng = random.Random(self.config.seed)

    def _sample_latency(self) -> float:
        """Return latency including uniformly distributed jitter."""

        jitter = self._rng.uniform(
            -self.config.jitter_ms,
            self.config.jitter_ms,
        )

        return max(0.0, self.config.latency_ms + jitter)

    def _calculate_transfer_time_ms(self, payload_bytes: int) -> float:
        """Calculate payload transfer time from configured bandwidth."""

        if payload_bytes < 0:
            raise ValueError("payload_bytes must be non-negative")

        payload_bits = payload_bytes * 8
        bandwidth_bits_per_second = (
            self.config.bandwidth_mbps * 1_000_000
        )

        return (
            payload_bits
            / bandwidth_bits_per_second
            * 1000.0
        )

    def transmit(self, payload_bytes: int) -> TransmissionResult:
        """
        Simulate one payload transmission.

        Returns latency, transfer time, total time, and success status.
        """

        latency_ms = self._sample_latency()

        transfer_time_ms = self._calculate_transfer_time_ms(
            payload_bytes
        )

        successful = (
            self._rng.random()
            >= self.config.packet_loss_rate
        )

        total_time_ms = latency_ms + transfer_time_ms

        return TransmissionResult(
            payload_bytes=payload_bytes,
            successful=successful,
            latency_ms=latency_ms,
            transfer_time_ms=transfer_time_ms,
            total_time_ms=total_time_ms,
        )

    def simulate_round(
        self,
        num_clients: int,
        payload_bytes: int,
    ) -> dict[str, float | int]:
        """
        Simulate client upload and server download communication
        for one federated-learning round.

        Each participating client:

        client -> server : payload_bytes
        server -> client : payload_bytes
        """

        if num_clients <= 0:
            raise ValueError("num_clients must be greater than zero")

        if payload_bytes < 0:
            raise ValueError("payload_bytes must be non-negative")

        uploads = [
            self.transmit(payload_bytes)
            for _ in range(num_clients)
        ]

        downloads = [
            self.transmit(payload_bytes)
            for _ in range(num_clients)
        ]

        successful_uploads = sum(
            result.successful for result in uploads
        )

        successful_downloads = sum(
            result.successful for result in downloads
        )

        upload_time_ms = sum(
            result.total_time_ms for result in uploads
        )

        download_time_ms = sum(
            result.total_time_ms for result in downloads
        )

        total_payload_bytes = (
            num_clients * payload_bytes * 2
        )

        return {
            "num_clients": num_clients,
            "payload_bytes_per_transfer": payload_bytes,
            "total_upload_bytes": num_clients * payload_bytes,
            "total_download_bytes": num_clients * payload_bytes,
            "total_communication_bytes": total_payload_bytes,
            "successful_uploads": successful_uploads,
            "successful_downloads": successful_downloads,
            "failed_uploads": num_clients - successful_uploads,
            "failed_downloads": num_clients - successful_downloads,
            "average_upload_latency_ms": (
                sum(r.latency_ms for r in uploads)
                / num_clients
            ),
            "average_download_latency_ms": (
                sum(r.latency_ms for r in downloads)
                / num_clients
            ),
            "upload_time_ms": upload_time_ms,
            "download_time_ms": download_time_ms,
            "total_communication_time_ms": (
                upload_time_ms + download_time_ms
            ),
        }

"""Predefined network scenarios for federated ACC experiments."""

from __future__ import annotations

from .network_simulator import NetworkConfig


NETWORK_SCENARIOS = {
    "ideal": NetworkConfig(
        latency_ms=10.0,
        jitter_ms=2.0,
        packet_loss_rate=0.00,
        bandwidth_mbps=100.0,
        seed=42,
    ),
    "good": NetworkConfig(
        latency_ms=30.0,
        jitter_ms=5.0,
        packet_loss_rate=0.01,
        bandwidth_mbps=50.0,
        seed=42,
    ),
    "moderate": NetworkConfig(
        latency_ms=50.0,
        jitter_ms=10.0,
        packet_loss_rate=0.02,
        bandwidth_mbps=10.0,
        seed=42,
    ),
    "poor": NetworkConfig(
        latency_ms=100.0,
        jitter_ms=25.0,
        packet_loss_rate=0.05,
        bandwidth_mbps=5.0,
        seed=42,
    ),
    "severe": NetworkConfig(
        latency_ms=200.0,
        jitter_ms=50.0,
        packet_loss_rate=0.10,
        bandwidth_mbps=1.0,
        seed=42,
    ),
}


def get_network_scenario(name: str) -> NetworkConfig:
    """Return a predefined network configuration."""

    normalized_name = name.strip().lower()

    if normalized_name not in NETWORK_SCENARIOS:
        available = ", ".join(sorted(NETWORK_SCENARIOS))
        raise ValueError(
            f"Unknown network scenario '{name}'. "
            f"Available scenarios: {available}"
        )

    return NETWORK_SCENARIOS[normalized_name]

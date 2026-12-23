from src.cloud.cloud_coordinator import CloudCoordinator
from src.cloud.cloud_simulator import (
    CloudInfrastructureSimulator,
)


def test_client_registration():
    coordinator = CloudCoordinator(
        expected_clients=10,
    )

    registrations = (
        coordinator.register_all_clients()
    )

    assert len(registrations) == 10
    assert len(coordinator.clients) == 10


def test_model_transmission_time():
    simulator = CloudInfrastructureSimulator()

    time_ms = simulator.transmission_time_ms(
        payload_bytes=45572,
        bandwidth_mbps=100,
    )

    assert time_ms > 0


def test_cloud_simulation():
    simulator = CloudInfrastructureSimulator(
        expected_clients=10,
        rounds=5,
        seed=42,
    )

    rows = simulator.run(
        secure_aggregation=True,
        dp_enabled=False,
    )

    assert len(rows) == 25

    assert all(
        row["expected_clients"] == 10
        for row in rows
    )

    assert all(
        row["secure_aggregation"]
        for row in rows
    )


def test_round_time_is_positive():
    simulator = CloudInfrastructureSimulator(
        expected_clients=10,
        rounds=1,
    )

    rows = simulator.run()

    assert all(
        row["total_round_time_ms"] > 0
        for row in rows
    )
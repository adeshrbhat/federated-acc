import numpy as np
import pytest

from src.federated.secure_strategy import (
    SecureAggregationCoordinator,
    apply_update,
    model_weights_to_update,
    secure_aggregation_status,
    secure_weighted_average,
)


def test_model_weights_to_update():
    global_weights = [
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([[1.0], [2.0]], dtype=np.float32),
    ]

    client_weights = [
        np.array([1.5, 1.0], dtype=np.float32),
        np.array([[2.0], [3.0]], dtype=np.float32),
    ]

    update = model_weights_to_update(
        global_weights,
        client_weights,
    )

    assert np.allclose(
        update[0],
        np.array([0.5, -1.0], dtype=np.float32),
    )

    assert np.allclose(
        update[1],
        np.array([[1.0], [1.0]], dtype=np.float32),
    )


def test_apply_update():
    global_weights = [
        np.array([1.0, 2.0], dtype=np.float32),
    ]

    update = [
        np.array([0.5, -1.0], dtype=np.float32),
    ]

    result = apply_update(
        global_weights,
        update,
    )

    assert np.allclose(
        result[0],
        np.array([1.5, 1.0], dtype=np.float32),
    )


def test_secure_aggregation_coordinator():
    coordinator = SecureAggregationCoordinator(
        num_clients=3,
        seed=42,
    )

    updates = [
        [np.array([1.0, 2.0], dtype=np.float32)],
        [np.array([3.0, 4.0], dtype=np.float32)],
        [np.array([5.0, 6.0], dtype=np.float32)],
    ]

    result = coordinator.aggregate_updates(updates)

    expected = np.array(
        [9.0, 12.0],
        dtype=np.float32,
    )

    assert np.allclose(
        result[0],
        expected,
        atol=1e-5,
    )


def test_secure_aggregation_changes_transmitted_values():
    coordinator = SecureAggregationCoordinator(
        num_clients=3,
        seed=42,
    )

    updates = [
        [np.array([1.0, 2.0], dtype=np.float32)],
        [np.array([3.0, 4.0], dtype=np.float32)],
        [np.array([5.0, 6.0], dtype=np.float32)],
    ]

    masked = [
        coordinator.secure_aggregation.mask_update(
            client_id,
            update,
        )
        for client_id, update in enumerate(updates)
    ]

    changed = any(
        not np.allclose(
            masked[i][0],
            updates[i][0],
        )
        for i in range(3)
    )

    assert changed


def test_secure_weighted_average():
    global_weights = [
        np.array([0.0, 0.0], dtype=np.float32),
    ]

    client_weights = [
        [np.array([1.0, 3.0], dtype=np.float32)],
        [np.array([3.0, 5.0], dtype=np.float32)],
    ]

    client_examples = [1, 3]

    result = secure_weighted_average(
        global_weights=global_weights,
        client_weights=client_weights,
        client_examples=client_examples,
        num_clients=2,
        seed=42,
    )

    expected = np.array(
        [
            (1.0 * 1 + 3.0 * 3) / 4,
            (3.0 * 1 + 5.0 * 3) / 4,
        ],
        dtype=np.float32,
    )

    assert np.allclose(
        result[0],
        expected,
        atol=1e-5,
    )


def test_requires_all_clients():
    coordinator = SecureAggregationCoordinator(
        num_clients=3,
    )

    updates = [
        [np.array([1.0], dtype=np.float32)],
        [np.array([2.0], dtype=np.float32)],
    ]

    with pytest.raises(ValueError):
        coordinator.aggregate_updates(updates)


def test_secure_aggregation_status():
    status = secure_aggregation_status()

    assert status["secure_aggregation"] is True
    assert status["method"] == "pairwise_additive_masking"
    assert status["requires_full_participation"] is True
    assert status["dropout_recovery"] is False
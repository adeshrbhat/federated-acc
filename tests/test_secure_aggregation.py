import numpy as np
import pytest

from src.security.secure_aggregation import (
    SecureAggregation,
    SecureAggregationConfig,
    arrays_close,
)


def make_update(seed: int):
    rng = np.random.default_rng(seed)

    return [
        rng.normal(size=(4, 3)).astype(np.float32),
        rng.normal(size=(3,)).astype(np.float32),
        rng.normal(size=(1,)).astype(np.float32),
    ]


def plain_sum(updates):
    return [
        np.sum(
            [update[i] for update in updates],
            axis=0,
        ).astype(np.float32)
        for i in range(len(updates[0]))
    ]


def test_pairwise_masks_cancel():
    secure = SecureAggregation(
        SecureAggregationConfig(num_clients=2, seed=42)
    )

    shapes = [(4, 3), (3,), (1,)]

    mask_01 = secure.pairwise_mask(
        client_id=0,
        peer_id=1,
        shapes=shapes,
    )

    mask_10 = secure.pairwise_mask(
        client_id=1,
        peer_id=0,
        shapes=shapes,
    )

    for a, b in zip(mask_01, mask_10):
        assert np.allclose(a + b, 0.0)


def test_secure_sum_equals_plain_sum_two_clients():
    updates = [
        make_update(1),
        make_update(2),
    ]

    secure = SecureAggregation(
        SecureAggregationConfig(num_clients=2, seed=42)
    )

    expected = plain_sum(updates)
    actual = secure.secure_aggregate(updates)

    assert arrays_close(actual, expected)


def test_secure_sum_equals_plain_sum_ten_clients():
    updates = [
        make_update(seed)
        for seed in range(10)
    ]

    secure = SecureAggregation(
        SecureAggregationConfig(num_clients=10, seed=42)
    )

    expected = plain_sum(updates)
    actual = secure.secure_aggregate(updates)

    assert arrays_close(actual, expected)


def test_masked_update_differs_from_original():
    update = make_update(10)

    secure = SecureAggregation(
        SecureAggregationConfig(num_clients=3, seed=42)
    )

    masked = secure.mask_update(
        client_id=0,
        update=update,
    )

    assert any(
        not np.allclose(a, b)
        for a, b in zip(update, masked)
    )


def test_tensor_shapes_are_preserved():
    update = make_update(10)

    secure = SecureAggregation(
        SecureAggregationConfig(num_clients=5, seed=42)
    )

    masked = secure.mask_update(
        client_id=2,
        update=update,
    )

    for original, masked_tensor in zip(update, masked):
        assert original.shape == masked_tensor.shape


def test_reproducibility():
    update = make_update(20)

    secure_a = SecureAggregation(
        SecureAggregationConfig(num_clients=4, seed=123)
    )

    secure_b = SecureAggregation(
        SecureAggregationConfig(num_clients=4, seed=123)
    )

    masked_a = secure_a.mask_update(0, update)
    masked_b = secure_b.mask_update(0, update)

    assert arrays_close(masked_a, masked_b)


def test_different_seed_changes_mask():
    update = make_update(20)

    secure_a = SecureAggregation(
        SecureAggregationConfig(num_clients=4, seed=123)
    )

    secure_b = SecureAggregation(
        SecureAggregationConfig(num_clients=4, seed=456)
    )

    masked_a = secure_a.mask_update(0, update)
    masked_b = secure_b.mask_update(0, update)

    assert any(
        not np.allclose(a, b)
        for a, b in zip(masked_a, masked_b)
    )


def test_invalid_client_id():
    secure = SecureAggregation(
        SecureAggregationConfig(num_clients=3)
    )

    with pytest.raises(ValueError):
        secure.mask_update(5, make_update(1))


def test_invalid_client_count():
    with pytest.raises(ValueError):
        SecureAggregationConfig(num_clients=1)


def test_empty_update_rejected():
    secure = SecureAggregation(
        SecureAggregationConfig(num_clients=2)
    )

    with pytest.raises(ValueError):
        secure.mask_update(0, [])


def test_wrong_number_of_clients_rejected():
    secure = SecureAggregation(
        SecureAggregationConfig(num_clients=3)
    )

    with pytest.raises(ValueError):
        secure.secure_aggregate([
            make_update(1),
            make_update(2),
        ])


def test_empty_aggregation_rejected():
    with pytest.raises(ValueError):
        SecureAggregation.aggregate([])

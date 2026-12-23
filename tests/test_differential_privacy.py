import numpy as np
import pytest

from src.security.differential_privacy import (
    DifferentialPrivacy,
    DifferentialPrivacyConfig,
)


def test_update_norm_is_calculated_correctly():
    update = [
        np.array([3.0, 4.0]),
    ]

    dp = DifferentialPrivacy(
        DifferentialPrivacyConfig(clipping_norm=10.0)
    )

    assert dp.update_l2_norm(update) == pytest.approx(5.0)


def test_large_update_is_clipped():
    update = [
        np.array([3.0, 4.0]),
    ]

    dp = DifferentialPrivacy(
        DifferentialPrivacyConfig(
            clipping_norm=1.0,
            noise_multiplier=0.0,
        )
    )

    clipped = dp.clip_update(update)

    assert dp.update_l2_norm(clipped) == pytest.approx(1.0)


def test_small_update_is_not_clipped():
    update = [
        np.array([0.3, 0.4]),
    ]

    dp = DifferentialPrivacy(
        DifferentialPrivacyConfig(
            clipping_norm=1.0,
            noise_multiplier=0.0,
        )
    )

    clipped = dp.clip_update(update)

    assert np.allclose(clipped[0], update[0])


def test_clipping_coefficient_is_correct():
    update = [
        np.array([3.0, 4.0]),
    ]

    dp = DifferentialPrivacy(
        DifferentialPrivacyConfig(clipping_norm=1.0)
    )

    assert dp.clipping_coefficient(update) == pytest.approx(0.2)


def test_zero_update_remains_zero_without_noise():
    update = [
        np.zeros((4,)),
    ]

    dp = DifferentialPrivacy(
        DifferentialPrivacyConfig(
            clipping_norm=1.0,
            noise_multiplier=0.0,
        )
    )

    result = dp.privatize_update(update)

    assert np.allclose(result[0], 0.0)


def test_zero_noise_preserves_clipped_update():
    update = [
        np.array([3.0, 4.0]),
        np.array([1.0, 2.0]),
    ]

    dp = DifferentialPrivacy(
        DifferentialPrivacyConfig(
            clipping_norm=2.0,
            noise_multiplier=0.0,
        )
    )

    result = dp.privatize_update(update)

    assert dp.update_l2_norm(result) == pytest.approx(2.0)


def test_noise_changes_update():
    update = [
        np.zeros((1000,)),
    ]

    dp = DifferentialPrivacy(
        DifferentialPrivacyConfig(
            clipping_norm=1.0,
            noise_multiplier=1.0,
            seed=42,
        )
    )

    result = dp.privatize_update(update)

    assert not np.allclose(result[0], update[0])


def test_seed_produces_reproducible_noise():
    update = [
        np.zeros((100,)),
    ]

    config = DifferentialPrivacyConfig(
        clipping_norm=1.0,
        noise_multiplier=0.5,
        seed=123,
    )

    dp_1 = DifferentialPrivacy(config)
    dp_2 = DifferentialPrivacy(config)

    result_1 = dp_1.privatize_update(update)
    result_2 = dp_2.privatize_update(update)

    assert np.array_equal(result_1[0], result_2[0])


def test_tensor_shapes_are_preserved():
    update = [
        np.zeros((4, 8)),
        np.zeros((8,)),
        np.zeros((8, 1)),
    ]

    dp = DifferentialPrivacy(
        DifferentialPrivacyConfig(
            clipping_norm=1.0,
            noise_multiplier=0.5,
            seed=42,
        )
    )

    result = dp.privatize_update(update)

    assert [x.shape for x in result] == [
        (4, 8),
        (8,),
        (8, 1),
    ]


def test_invalid_clipping_norm_is_rejected():
    with pytest.raises(ValueError):
        DifferentialPrivacyConfig(clipping_norm=0.0)


def test_negative_noise_multiplier_is_rejected():
    with pytest.raises(ValueError):
        DifferentialPrivacyConfig(
            clipping_norm=1.0,
            noise_multiplier=-0.1,
        )


def test_empty_update_is_rejected():
    dp = DifferentialPrivacy(
        DifferentialPrivacyConfig(clipping_norm=1.0)
    )

    with pytest.raises(ValueError):
        dp.update_l2_norm([])
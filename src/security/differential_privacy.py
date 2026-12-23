"""
Differential privacy utilities for federated model updates.

The implementation applies update-level Gaussian differential privacy:

1. Compute the L2 norm of a model update.
2. Clip the update to a configured maximum norm.
3. Add Gaussian noise proportional to the clipping norm.

This module operates on NumPy arrays and is independent of Flower so that
the privacy mechanism can be tested before integration with federated
training.

Important:
This implementation is a research/prototype mechanism. Formal end-to-end
privacy accounting (epsilon/delta over multiple rounds) must be performed
before making a formal privacy guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DifferentialPrivacyConfig:
    """Configuration for update-level Gaussian differential privacy."""

    clipping_norm: float = 1.0
    noise_multiplier: float = 0.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.clipping_norm <= 0:
            raise ValueError("clipping_norm must be greater than zero")

        if self.noise_multiplier < 0:
            raise ValueError("noise_multiplier cannot be negative")


class DifferentialPrivacy:
    """Apply clipping and Gaussian noise to model updates."""

    def __init__(self, config: DifferentialPrivacyConfig) -> None:
        self.config = config
        self._rng = np.random.default_rng(config.seed)

    @staticmethod
    def update_l2_norm(update: list[np.ndarray]) -> float:
        """Calculate the global L2 norm across all model tensors."""

        if not update:
            raise ValueError("update cannot be empty")

        squared_sum = 0.0

        for tensor in update:
            array = np.asarray(tensor, dtype=np.float64)
            squared_sum += float(np.sum(np.square(array)))

        return float(np.sqrt(squared_sum))

    def clip_update(
        self,
        update: list[np.ndarray],
    ) -> list[np.ndarray]:
        """
        Clip the complete model update to the configured L2 norm.

        Every tensor is multiplied by the same clipping coefficient so that
        the complete update is treated as one vector.
        """

        norm = self.update_l2_norm(update)

        if norm == 0.0:
            return [np.array(tensor, copy=True) for tensor in update]

        clipping_coefficient = min(
            1.0,
            self.config.clipping_norm / norm,
        )

        return [
            np.asarray(tensor) * clipping_coefficient
            for tensor in update
        ]

    def add_gaussian_noise(
        self,
        update: list[np.ndarray],
    ) -> list[np.ndarray]:
        """Add Gaussian noise to each tensor in the update."""

        if self.config.noise_multiplier == 0.0:
            return [np.array(tensor, copy=True) for tensor in update]

        noise_scale = (
            self.config.noise_multiplier
            * self.config.clipping_norm
        )

        noisy_update: list[np.ndarray] = []

        for tensor in update:
            array = np.asarray(tensor)

            noise = self._rng.normal(
                loc=0.0,
                scale=noise_scale,
                size=array.shape,
            )

            noisy_update.append(
                array + noise.astype(array.dtype, copy=False)
            )

        return noisy_update

    def privatize_update(
        self,
        update: list[np.ndarray],
    ) -> list[np.ndarray]:
        """
        Clip an update and then add Gaussian noise.
        """

        clipped_update = self.clip_update(update)

        return self.add_gaussian_noise(clipped_update)

    def clipping_coefficient(
        self,
        update: list[np.ndarray],
    ) -> float:
        """Return the coefficient that would be applied during clipping."""

        norm = self.update_l2_norm(update)

        if norm == 0.0:
            return 1.0

        return min(
            1.0,
            self.config.clipping_norm / norm,
        )


def privatize_model_update(
    update: list[np.ndarray],
    clipping_norm: float,
    noise_multiplier: float = 0.0,
    seed: int | None = None,
) -> list[np.ndarray]:
    """Convenience function for applying differential privacy."""

    config = DifferentialPrivacyConfig(
        clipping_norm=clipping_norm,
        noise_multiplier=noise_multiplier,
        seed=seed,
    )

    return DifferentialPrivacy(config).privatize_update(update)

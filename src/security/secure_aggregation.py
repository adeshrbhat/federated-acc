"""
Secure aggregation prototype for federated model updates.

Uses pairwise additive masks. For every client pair (i, j), the lower
client adds a deterministic pairwise mask and the higher client subtracts
the same mask. Therefore all pairwise masks cancel during aggregation.

This is a research prototype and does not claim production-grade secure
aggregation or protection against client/server collusion.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SecureAggregationConfig:
    """Configuration for the secure aggregation prototype."""

    num_clients: int
    seed: int = 42

    def __post_init__(self) -> None:
        if self.num_clients < 2:
            raise ValueError("num_clients must be at least 2")


class SecureAggregation:
    """
    Pairwise-mask secure aggregation for NumPy model updates.

    Each pair of clients derives the same mask. The client with the lower
    ID adds it, while the client with the higher ID subtracts it.
    """

    def __init__(self, config: SecureAggregationConfig) -> None:
        self.config = config

    def _pair_seed(self, client_a: int, client_b: int) -> int:
        if client_a == client_b:
            raise ValueError("A client cannot form a pair with itself")

        low, high = sorted((client_a, client_b))

        material = (
            f"{self.config.seed}:{low}:{high}"
        ).encode("utf-8")

        digest = hashlib.sha256(material).digest()

        return int.from_bytes(digest[:8], "little", signed=False)

    def pairwise_mask(
        self,
        client_id: int,
        peer_id: int,
        shapes: list[tuple[int, ...]],
        dtype=np.float32,
    ) -> list[np.ndarray]:
        """Generate the signed pairwise mask for one client-peer pair."""

        if not 0 <= client_id < self.config.num_clients:
            raise ValueError(f"Invalid client_id: {client_id}")

        if not 0 <= peer_id < self.config.num_clients:
            raise ValueError(f"Invalid peer_id: {peer_id}")

        if client_id == peer_id:
            raise ValueError("client_id and peer_id must differ")

        rng = np.random.default_rng(
            self._pair_seed(client_id, peer_id)
        )

        masks = [
            rng.normal(
                loc=0.0,
                scale=1.0,
                size=shape,
            ).astype(dtype)
            for shape in shapes
        ]

        # Lower client adds; higher client subtracts.
        if client_id > peer_id:
            masks = [-mask for mask in masks]

        return masks

    def mask_update(
        self,
        client_id: int,
        update: list[np.ndarray],
    ) -> list[np.ndarray]:
        """
        Apply all pairwise masks to one client's update.
        """

        if not 0 <= client_id < self.config.num_clients:
            raise ValueError(f"Invalid client_id: {client_id}")

        if not update:
            raise ValueError("update cannot be empty")

        shapes = [np.asarray(tensor).shape for tensor in update]

        masked = [
            np.asarray(tensor, dtype=np.float32).copy()
            for tensor in update
        ]

        for peer_id in range(self.config.num_clients):
            if peer_id == client_id:
                continue

            masks = self.pairwise_mask(
                client_id=client_id,
                peer_id=peer_id,
                shapes=shapes,
            )

            masked = [
                tensor + mask
                for tensor, mask in zip(masked, masks)
            ]

        return masked

    @staticmethod
    def aggregate(
        masked_updates: list[list[np.ndarray]],
    ) -> list[np.ndarray]:
        """Aggregate masked client updates."""

        if not masked_updates:
            raise ValueError("masked_updates cannot be empty")

        tensor_count = len(masked_updates[0])

        if tensor_count == 0:
            raise ValueError("updates cannot be empty")

        for update in masked_updates:
            if len(update) != tensor_count:
                raise ValueError(
                    "All updates must contain the same number of tensors"
                )

        result = []

        for tensor_index in range(tensor_count):
            tensors = [
                np.asarray(update[tensor_index], dtype=np.float64)
                for update in masked_updates
            ]

            result.append(
                np.sum(tensors, axis=0).astype(np.float32)
            )

        return result

    def secure_aggregate(
        self,
        updates: list[list[np.ndarray]],
    ) -> list[np.ndarray]:
        """
        Mask and aggregate all participating client updates.
        """

        if len(updates) != self.config.num_clients:
            raise ValueError(
                "Number of updates must equal configured number of clients"
            )

        masked_updates = [
            self.mask_update(client_id, update)
            for client_id, update in enumerate(updates)
        ]

        return self.aggregate(masked_updates)


def arrays_close(
    first: list[np.ndarray],
    second: list[np.ndarray],
    atol: float = 1e-5,
) -> bool:
    """Compare two model-update lists."""

    if len(first) != len(second):
        return False

    return all(
        np.allclose(a, b, atol=atol, rtol=1e-5)
        for a, b in zip(first, second)
    )

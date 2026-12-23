"""
SecureFedAvg strategy for the federated ACC project.

This module provides:

1. SecureAggregationCoordinator
2. model_weights_to_update()
3. apply_update()
4. secure_aggregation_status()
5. secure_weighted_average()
6. SecureFedAvg

The implementation extends Flower's FedAvg strategy and replaces
standard model-weight aggregation with the project's validated
pairwise-mask secure aggregation prototype.

Research prototype limitations:
- all configured clients must participate
- no dropout recovery
- no malicious-client robustness
- no cryptographic key exchange
- no formal security proof
- deterministic pairwise masks are used for controlled experiments
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from flwr.app import ArrayRecord, Message, MetricRecord
from flwr.serverapp.strategy import FedAvg

from src.security.secure_aggregation import (
    SecureAggregation,
    SecureAggregationConfig,
)


# ======================================================================
# SECURE AGGREGATION COORDINATOR
# ======================================================================


class SecureAggregationCoordinator:
    """
    Coordinates pairwise-mask secure aggregation for a controlled
    federated experiment.

    Every configured client must participate because the current
    pairwise-mask prototype does not implement dropout recovery.
    """

    def __init__(
        self,
        num_clients: int,
        seed: int = 42,
    ) -> None:

        if num_clients < 2:
            raise ValueError(
                "num_clients must be at least 2"
            )

        self.num_clients = int(num_clients)
        self.seed = int(seed)

        self.secure_aggregation = SecureAggregation(
            SecureAggregationConfig(
                num_clients=self.num_clients,
                seed=self.seed,
            )
        )

    def aggregate_updates(
        self,
        updates: list[list[np.ndarray]],
    ) -> list[np.ndarray]:
        """
        Securely aggregate all participating client updates.
        """

        if len(updates) != self.num_clients:
            raise ValueError(
                "Secure aggregation requires all configured "
                f"clients: expected {self.num_clients}, "
                f"received {len(updates)}."
            )

        return self.secure_aggregation.secure_aggregate(
            updates
        )


# ======================================================================
# MODEL UPDATE HELPERS
# ======================================================================


def model_weights_to_update(
    global_weights: list[np.ndarray],
    client_weights: list[np.ndarray],
) -> list[np.ndarray]:
    """
    Convert client model weights into a model update.

    Formula:

        update_i = client_weights_i - global_weights
    """

    if len(global_weights) != len(client_weights):
        raise ValueError(
            "Global and client models must contain the same "
            "number of tensors."
        )

    updates: list[np.ndarray] = []

    for global_weight, client_weight in zip(
        global_weights,
        client_weights,
    ):

        global_array = np.asarray(
            global_weight,
            dtype=np.float32,
        )

        client_array = np.asarray(
            client_weight,
            dtype=np.float32,
        )

        if global_array.shape != client_array.shape:
            raise ValueError(
                "Global and client tensor shapes do not match."
            )

        updates.append(
            (
                client_array - global_array
            ).astype(np.float32)
        )

    return updates


def apply_update(
    global_weights: list[np.ndarray],
    aggregated_update: list[np.ndarray],
) -> list[np.ndarray]:
    """
    Apply an aggregated model update to global model weights.

    Formula:

        W_new = W_global + aggregated_update
    """

    if len(global_weights) != len(aggregated_update):
        raise ValueError(
            "Global weights and aggregated update must contain "
            "the same number of tensors."
        )

    new_weights: list[np.ndarray] = []

    for global_weight, update in zip(
        global_weights,
        aggregated_update,
    ):

        global_array = np.asarray(
            global_weight,
            dtype=np.float32,
        )

        update_array = np.asarray(
            update,
            dtype=np.float32,
        )

        if global_array.shape != update_array.shape:
            raise ValueError(
                "Global weight and update tensor shapes do not match."
            )

        new_weights.append(
            (
                global_array + update_array
            ).astype(np.float32)
        )

    return new_weights


# ======================================================================
# SECURITY METADATA
# ======================================================================


def secure_aggregation_status() -> dict[str, object]:
    """
    Return metadata describing the current secure aggregation
    implementation and its research-prototype limitations.
    """

    return {
        "secure_aggregation": True,
        "method": "pairwise_additive_masking",
        "requires_full_participation": True,
        "dropout_recovery": False,
        "malicious_client_protection": False,
        "cryptographic_key_exchange": False,
        "formal_security_proof": False,
    }


# ======================================================================
# WEIGHTED SECURE AGGREGATION HELPER
# ======================================================================


def secure_weighted_average(
    global_weights: list[np.ndarray],
    client_weights: list[list[np.ndarray]],
    client_examples: list[int],
    num_clients: int,
    seed: int = 42,
) -> list[np.ndarray]:
    """
    Perform weighted federated averaging using secure aggregation.

    Standard FedAvg:

        W_new =
            W_global +
            sum(
                n_i / sum(n_j)
                * (W_i - W_global)
            )

    The weighted updates are masked before aggregation.
    """

    # --------------------------------------------------------------
    # Validate number of clients.
    # --------------------------------------------------------------

    if num_clients < 2:
        raise ValueError(
            "num_clients must be at least 2."
        )

    if len(client_weights) != num_clients:
        raise ValueError(
            f"Expected {num_clients} client updates, "
            f"received {len(client_weights)}."
        )

    if len(client_examples) != num_clients:
        raise ValueError(
            "client_examples must contain one value per client."
        )

    # --------------------------------------------------------------
    # Validate client example counts.
    # --------------------------------------------------------------

    if any(
        int(num_examples) <= 0
        for num_examples in client_examples
    ):
        raise ValueError(
            "Each client must have at least one example."
        )

    total_examples = float(
        sum(client_examples)
    )

    if total_examples <= 0:
        raise ValueError(
            "Total number of client examples must be positive."
        )

    # --------------------------------------------------------------
    # Convert each client model to a weighted update.
    # --------------------------------------------------------------

    weighted_updates: list[list[np.ndarray]] = []

    for weights, examples in zip(
        client_weights,
        client_examples,
    ):

        if len(weights) != len(global_weights):
            raise ValueError(
                "Client model tensor count does not match "
                "the global model."
            )

        client_fraction = (
            float(examples)
            / total_examples
        )

        update = model_weights_to_update(
            global_weights,
            weights,
        )

        weighted_update = [
            (
                client_fraction
                * delta
            ).astype(np.float32)
            for delta in update
        ]

        weighted_updates.append(
            weighted_update
        )

    # --------------------------------------------------------------
    # Secure aggregation.
    # --------------------------------------------------------------

    coordinator = SecureAggregationCoordinator(
        num_clients=num_clients,
        seed=seed,
    )

    aggregated_update = (
        coordinator.aggregate_updates(
            weighted_updates
        )
    )

    # --------------------------------------------------------------
    # Reconstruct global model.
    # --------------------------------------------------------------

    return apply_update(
        global_weights,
        aggregated_update,
    )


# ======================================================================
# FLOWER SECURE FEDAVG STRATEGY
# ======================================================================


class SecureFedAvg(FedAvg):
    """
    Flower FedAvg strategy with pairwise-mask secure aggregation.

    The strategy keeps the standard FedAvg example-based weighting
    while replacing the normal model aggregation operation.

    Flower 1.36.0 integration point:

        FedAvg.aggregate_train()

    Client messages contain:

        "arrays"  -> ArrayRecord
        "metrics" -> MetricRecord

    The metric:

        "num-examples"

    is used for FedAvg weighting.
    """

    def __init__(
        self,
        *args,
        secure_aggregation_seed: int = 42,
        **kwargs,
    ) -> None:

        super().__init__(
            *args,
            **kwargs,
        )

        self.secure_aggregation_seed = int(
            secure_aggregation_seed
        )

        self._global_arrays: list[np.ndarray] | None = None

    # ------------------------------------------------------------------
    # INITIAL MODEL
    # ------------------------------------------------------------------

    def set_initial_arrays(
        self,
        arrays: ArrayRecord,
    ) -> None:
        """
        Store the initial global model weights.

        This must be called before the first training aggregation.
        """

        self._global_arrays = [
            np.asarray(
                array,
                dtype=np.float32,
            ).copy()
            for array in arrays.to_numpy_ndarrays()
        ]

    # ------------------------------------------------------------------
    # START
    # ------------------------------------------------------------------

    def start(
        self,
        *,
        grid,
        initial_arrays,
        num_rounds=3,
        timeout=3600,
        train_config=None,
        evaluate_config=None,
        evaluate_fn=None,
    ):
        """
        Start Flower training while capturing the initial global
        model arrays required by secure aggregation.
        """

        self.set_initial_arrays(initial_arrays)

        return super().start(
            grid=grid,
            initial_arrays=initial_arrays,
            num_rounds=num_rounds,
            timeout=timeout,
            train_config=train_config,
            evaluate_config=evaluate_config,
            evaluate_fn=evaluate_fn,
        )
    # ------------------------------------------------------------------
    # TRAINING AGGREGATION
    # ------------------------------------------------------------------

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[
        ArrayRecord | None,
        MetricRecord | None,
    ]:
        """
        Securely aggregate client training responses.

        Flow:

            Client model weights
                -> Convert to updates
                -> FedAvg example weighting
                -> Pairwise masking
                -> Secure aggregation
                -> Reconstruct global model
        """

        # --------------------------------------------------------------
        # Flower validates replies first.
        # --------------------------------------------------------------

        valid_replies, _ = (
            self._check_and_log_replies(
                replies,
                is_train=True,
            )
        )

        if not valid_replies:
            return None, None

        # --------------------------------------------------------------
        # Ensure initial model is available.
        # --------------------------------------------------------------

        if self._global_arrays is None:
            raise RuntimeError(
                "SecureFedAvg has not been initialized with "
                "global model arrays."
            )

        # --------------------------------------------------------------
        # Current secure aggregation prototype requires full
        # participation.
        # --------------------------------------------------------------

        if len(valid_replies) != self.min_train_nodes:
            raise RuntimeError(
                "SecureFedAvg requires full participation. "
                f"Expected {self.min_train_nodes} valid replies, "
                f"received {len(valid_replies)}."
            )

        # --------------------------------------------------------------
        # Extract message contents.
        # --------------------------------------------------------------

        reply_contents = [
            message.content
            for message in valid_replies
        ]

        client_weights: list[list[np.ndarray]] = []
        client_examples: list[int] = []

        # --------------------------------------------------------------
        # Extract model weights and training-example counts.
        # --------------------------------------------------------------

        for content in reply_contents:

            arrays = content[
                self.arrayrecord_key
            ]

            weights = [
                np.asarray(
                    array,
                    dtype=np.float32,
                )
                for array in arrays.to_numpy_ndarrays()
            ]

            client_weights.append(
                weights
            )

            metrics = content.get(
                "metrics"
            )

            if metrics is None:
                raise ValueError(
                    "Client reply does not contain a metrics record."
                )

            if "num-examples" not in metrics:
                raise ValueError(
                    "Client metrics do not contain 'num-examples'."
                )

            examples = int(
                metrics["num-examples"]
            )

            if examples <= 0:
                raise ValueError(
                    "Client must report a positive number of examples."
                )

            client_examples.append(
                examples
            )

        # --------------------------------------------------------------
        # Validate tensor structure.
        # --------------------------------------------------------------

        expected_tensor_count = len(
            self._global_arrays
        )

        for client_index, weights in enumerate(
            client_weights
        ):

            if len(weights) != expected_tensor_count:
                raise ValueError(
                    "Client "
                    f"{client_index} returned "
                    f"{len(weights)} tensors, but the global "
                    f"model contains {expected_tensor_count}."
                )

            for tensor_index, (
                global_weight,
                client_weight,
            ) in enumerate(
                zip(
                    self._global_arrays,
                    weights,
                )
            ):

                if global_weight.shape != client_weight.shape:
                    raise ValueError(
                        "Tensor shape mismatch for client "
                        f"{client_index}, tensor "
                        f"{tensor_index}: "
                        f"global={global_weight.shape}, "
                        f"client={client_weight.shape}."
                    )

        # --------------------------------------------------------------
        # Convert model weights to weighted updates.
        #
        # Standard FedAvg:
        #
        #   W_new =
        #       W_global +
        #       sum(
        #           n_i / total_n
        #           * (W_i - W_global)
        #       )
        #
        # The weighted updates are masked before aggregation.
        # --------------------------------------------------------------

        total_examples = float(
            sum(client_examples)
        )

        weighted_updates: list[
            list[np.ndarray]
        ] = []

        for weights, examples in zip(
            client_weights,
            client_examples,
        ):

            client_fraction = (
                float(examples)
                / total_examples
            )

            client_update = (
                model_weights_to_update(
                    self._global_arrays,
                    weights,
                )
            )

            weighted_update = [
                (
                    client_fraction
                    * delta
                ).astype(np.float32)
                for delta in client_update
            ]

            weighted_updates.append(
                weighted_update
            )

        # --------------------------------------------------------------
        # Secure aggregation.
        #
        # A different seed is used for every server round.
        # --------------------------------------------------------------

        secure_aggregator = SecureAggregation(
            SecureAggregationConfig(
                num_clients=len(
                    weighted_updates
                ),
                seed=(
                    self.secure_aggregation_seed
                    + int(server_round)
                ),
            )
        )

        aggregated_update = (
            secure_aggregator.secure_aggregate(
                weighted_updates
            )
        )

        # --------------------------------------------------------------
        # Reconstruct global model.
        # --------------------------------------------------------------

        new_global_arrays = apply_update(
            self._global_arrays,
            aggregated_update,
        )

        # --------------------------------------------------------------
        # Update internal global model state.
        # --------------------------------------------------------------

        self._global_arrays = [
            array.copy()
            for array in new_global_arrays
        ]

        # --------------------------------------------------------------
        # Keep Flower's normal weighted metric aggregation.
        # --------------------------------------------------------------

        aggregated_metrics = (
            self.train_metrics_aggr_fn(
                reply_contents,
                self.weighted_by_key,
            )
        )

        # --------------------------------------------------------------
        # Return the new global model.
        # --------------------------------------------------------------

        return (
            ArrayRecord(
                new_global_arrays
            ),
            aggregated_metrics,
        )
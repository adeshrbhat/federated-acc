"""Flower ClientApp for simulated connected-vehicle ACC clients."""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from src.security.differential_privacy import (
    DifferentialPrivacy,
    DifferentialPrivacyConfig,
)

from .task import build_model, load_client_data


app = ClientApp()


def _client_id(context: Context) -> int:
    """Validate and return the simulated vehicle client ID."""

    value = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    expected_num_clients = int(
        context.run_config["expected-num-clients"]
    )

    if num_partitions != expected_num_clients:
        raise ValueError(
            "Flower's simulated-client count does not match the run "
            f"configuration ({num_partitions} != {expected_num_clients})."
        )

    if not 0 <= value < expected_num_clients:
        raise ValueError(f"Invalid partition-id: {value}")

    return value


def _get_bool_config(context: Context, key: str, default: bool = False) -> bool:
    """Read a boolean Flower run configuration value."""

    value = context.run_config.get(key, default)

    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        return value.strip().lower() in {
            "true",
            "1",
            "yes",
            "on",
        }

    return bool(value)


def _apply_differential_privacy(
    global_weights: list[np.ndarray],
    local_weights: list[np.ndarray],
    clipping_norm: float,
    noise_multiplier: float,
    seed: int | None,
) -> tuple[list[np.ndarray], float, float]:
    """
    Apply DP to the local model update.

    Returns:
        private_weights:
            Global weights plus the privatized local update.

        update_norm:
            L2 norm of the original local model update.

        clipping_coefficient:
            Coefficient applied to the update during clipping.
    """

    update = [
        np.asarray(local, dtype=np.float32)
        - np.asarray(global_weight, dtype=np.float32)
        for global_weight, local in zip(global_weights, local_weights)
    ]

    dp = DifferentialPrivacy(
        DifferentialPrivacyConfig(
            clipping_norm=clipping_norm,
            noise_multiplier=noise_multiplier,
            seed=seed,
        )
    )

    update_norm = dp.update_l2_norm(update)
    clipping_coefficient = dp.clipping_coefficient(update)

    private_update = dp.privatize_update(update)

    private_weights = [
        (
            np.asarray(global_weight, dtype=np.float32)
            + np.asarray(private_delta, dtype=np.float32)
        ).astype(np.float32)
        for global_weight, private_delta in zip(
            global_weights,
            private_update,
        )
    ]

    return (
        private_weights,
        update_norm,
        clipping_coefficient,
    )


@app.train()
def train(msg: Message, context: Context) -> Message:
    """
    Train the received global model on one client's private data.

    When DP is enabled, the client computes a local model update,
    clips it, adds Gaussian noise, and reconstructs the transmitted
    model weights from the privatized update.
    """

    tf.keras.backend.clear_session()

    client_id = _client_id(context)

    learning_rate = float(
        context.run_config["learning-rate"]
    )

    local_epochs = int(
        context.run_config["local-epochs"]
    )

    batch_size = int(
        context.run_config["batch-size"]
    )

    dp_enabled = _get_bool_config(
        context,
        "dp-enabled",
        default=False,
    )

    project_root = context.run_config.get("project-root")

    x_train, y_train = load_client_data(
        client_id,
        "train",
        project_root=project_root,
    )

    model = build_model(
        learning_rate=learning_rate
    )

    global_weights = [
        np.array(weight, copy=True)
        for weight in msg.content["arrays"].to_numpy_ndarrays()
    ]

    model.set_weights(global_weights)

    history = model.fit(
        x_train,
        y_train,
        epochs=local_epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=0,
    )

    local_weights = model.get_weights()

    if dp_enabled:
        clipping_norm = float(
            context.run_config.get(
                "dp-clipping-norm",
                1.0,
            )
        )

        noise_multiplier = float(
            context.run_config.get(
                "dp-noise-multiplier",
                0.5,
            )
        )

        seed_value = context.run_config.get(
            "dp-seed",
            None,
        )

        seed = (
            int(seed_value)
            if seed_value is not None
            else None
        )

        (
            transmitted_weights,
            update_norm,
            clipping_coefficient,
        ) = _apply_differential_privacy(
            global_weights=global_weights,
            local_weights=local_weights,
            clipping_norm=clipping_norm,
            noise_multiplier=noise_multiplier,
            seed=seed,
        )
    else:
        transmitted_weights = local_weights
        update_norm = 0.0
        clipping_coefficient = 1.0

    train_loss = float(
        history.history["loss"][-1]
    )

    train_mae = float(
        history.history["mae"][-1]
    )

    train_rmse = float(
        history.history["rmse"][-1]
    )

    metrics = MetricRecord(
        {
            "num-examples": len(x_train),
            "train-loss": train_loss,
            "train-mae": train_mae,
            "train-rmse": train_rmse,
            "dp-enabled": float(dp_enabled),
            "update-norm": float(update_norm),
            "clipping-coefficient": float(
                clipping_coefficient
            ),
        }
    )

    content = RecordDict(
        {
            "arrays": ArrayRecord(
                transmitted_weights
            ),
            "metrics": metrics,
        }
    )

    return Message(
        content=content,
        reply_to=msg,
    )


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate the received global model on validation data."""

    tf.keras.backend.clear_session()

    client_id = _client_id(context)

    learning_rate = float(
        context.run_config["learning-rate"]
    )

    batch_size = int(
        context.run_config["batch-size"]
    )

    project_root = context.run_config.get("project-root")

    x_val, y_val = load_client_data(
        client_id,
        "validation",
        project_root=project_root,
    )

    model = build_model(
        learning_rate=learning_rate
    )

    model.set_weights(
        msg.content["arrays"].to_numpy_ndarrays()
    )

    values = model.evaluate(
        x_val,
        y_val,
        batch_size=batch_size,
        verbose=0,
        return_dict=True,
    )

    metrics = MetricRecord(
        {
            "num-examples": len(x_val),
            "eval-loss": float(values["loss"]),
            "eval-mae": float(values["mae"]),
            "eval-rmse": float(values["rmse"]),
        }
    )

    return Message(
        content=RecordDict(
            {"metrics": metrics}
        ),
        reply_to=msg,
    )
"""Shared TensorFlow model and client-data utilities for the ACC FL experiment."""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
# Flower installs/copies the application into .flwr/apps during execution.
# ACC_PROJECT_ROOT allows the application to locate the actual project root.
PROJECT_ROOT = Path(
    os.environ.get(
        "ACC_PROJECT_ROOT",
        Path(__file__).resolve().parents[2],
    )
).resolve()

CLIENTS_DIR = PROJECT_ROOT / "data" / "clients"
SCALER_PATH = PROJECT_ROOT / "data" / "clients" / "acc_feature_scaler.joblib"


# ---------------------------------------------------------------------------
# ACC features and target
# ---------------------------------------------------------------------------
FEATURES = [
    "Velocity",
    "Acceleration",
    "SpaceGap",
    "L_Approach",
    "R_Approach",
    "L_Adjacent",
    "R_Adjacent",
]

TARGET = "future_space_gap"


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------
def build_model(learning_rate: float = 1e-3) -> tf.keras.Model:
    """Build the DNN used for federated ACC prediction."""

    inputs = tf.keras.Input(
        shape=(len(FEATURES),),
        name="acc_features",
    )

    x = tf.keras.layers.Dense(
        128,
        activation="relu",
        name="dense_128",
    )(inputs)

    x = tf.keras.layers.Dropout(
        0.20,
        name="dropout_20",
    )(x)

    x = tf.keras.layers.Dense(
        64,
        activation="relu",
        name="dense_64",
    )(x)

    x = tf.keras.layers.Dropout(
        0.20,
        name="dropout_20_b",
    )(x)

    x = tf.keras.layers.Dense(
        32,
        activation="relu",
        name="dense_32",
    )(x)

    outputs = tf.keras.layers.Dense(
        1,
        activation="linear",
        name="future_space_gap",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="federated_acc_dnn",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
        ),
        loss=tf.keras.losses.Huber(),
        metrics=[
            tf.keras.metrics.MeanAbsoluteError(
                name="mae"
            ),
            tf.keras.metrics.RootMeanSquaredError(
                name="rmse"
            ),
        ],
    )

    return model


# ---------------------------------------------------------------------------
# Scaler
# ---------------------------------------------------------------------------
def load_scaler(path: Path | None = None):
    """Load the scaler fitted on the centralized training data.

    Parameters
    ----------
    path:
        Optional explicit path to the scaler file.  When omitted the
        module-level SCALER_PATH constant is used.
    """

    scaler_path = Path(path) if path is not None else SCALER_PATH

    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Required train-fitted scaler not found: {scaler_path}"
        )

    return joblib.load(scaler_path)


# ---------------------------------------------------------------------------
# Client CSV path
# ---------------------------------------------------------------------------
def client_csv_path(
    client_id: int,
    split: str,
    project_root: Path | str | None = None,
) -> Path:
    """Return the CSV path belonging to a simulated vehicle client."""

    if not 0 <= client_id <= 9:
        raise ValueError(
            f"client_id must be in [0, 9], got {client_id}"
        )

    if split not in {
        "train",
        "validation",
        "test",
    }:
        raise ValueError(
            f"Unsupported split: {split}"
        )

    base_dir = (
        Path(project_root).resolve() / "data" / "clients"
        if project_root is not None
        else CLIENTS_DIR
    )

    return (
        base_dir
        / f"client_{client_id + 1:02d}"
        / f"{split}.csv"
    )


# ---------------------------------------------------------------------------
# Client data loader
# ---------------------------------------------------------------------------
def load_client_data(
    client_id: int,
    split: str,
    project_root: Path | str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load one local client dataset.

    The centralized train-fitted scaler is applied locally.
    Raw client data is not transmitted to the server.
    """

    path = client_csv_path(
        client_id,
        split,
        project_root=project_root,
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Client data not found: {path}"
        )

    columns = FEATURES + [TARGET]

    df = pd.read_csv(
        path,
        usecols=columns,
        low_memory=False,
    )

    if df[columns].isna().any().any():
        raise ValueError(
            f"Missing values found in {path}"
        )

    x = df[FEATURES].to_numpy(
        dtype=np.float32
    )

    y = df[TARGET].to_numpy(
        dtype=np.float32
    )

    scaler_path = (
        Path(project_root).resolve() / "data" / "clients" / "acc_feature_scaler.joblib"
        if project_root is not None
        else SCALER_PATH
    )

    scaler = load_scaler(scaler_path)

    x = scaler.transform(x).astype(
        np.float32
    )

    return x, y


# ---------------------------------------------------------------------------
# Regression metrics
# ---------------------------------------------------------------------------
def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calculate MAE, RMSE and R2."""

    y_true = np.asarray(
        y_true,
        dtype=np.float64,
    ).reshape(-1)

    y_pred = np.asarray(
        y_pred,
        dtype=np.float64,
    ).reshape(-1)

    error = y_pred - y_true

    mse = float(
        np.mean(error**2)
    )

    mae = float(
        np.mean(np.abs(error))
    )

    rmse = float(
        np.sqrt(mse)
    )

    ss_res = float(
        np.sum(error**2)
    )

    centered = (
        y_true - float(np.mean(y_true))
    )

    ss_tot = float(
        np.sum(centered**2)
    )

    r2 = (
        float(1.0 - ss_res / ss_tot)
        if ss_tot > 0
        else 0.0
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }
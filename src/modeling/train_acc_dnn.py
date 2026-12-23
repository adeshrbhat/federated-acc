"""
Centralized ACC DNN Training Pipeline
Project:
Cloud Assisted Federated Deep Neural Network Training Framework
for Adaptive Cruise Control Optimization in Connected Vehicle Ecosystems.

Purpose:
Train a centralized deep neural network baseline before federated learning.

Input features:
    Velocity
    Acceleration
    SpaceGap
    L_Approach
    R_Approach
    L_Adjacent
    R_Adjacent

Target:
    future_space_gap

Important:
- The source dataset already contains chronological train/validation/test splits.
- The scaler is fitted ONLY on the training split.
- Raw data is never modified.
- Outputs are written under models/ and results/centralized/.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

# Reduce unnecessary TensorFlow console noise before importing TensorFlow.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "acc_ready_dataset.csv"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results" / "centralized"

MODEL_PATH = MODEL_DIR / "acc_dnn.keras"
SCALER_PATH = MODEL_DIR / "acc_feature_scaler.joblib"
CONFIG_PATH = MODEL_DIR / "acc_dnn_config.json"

HISTORY_PATH = RESULTS_DIR / "training_history.csv"
METRICS_PATH = RESULTS_DIR / "metrics.json"
PREDICTIONS_PATH = RESULTS_DIR / "test_predictions.csv"
LOSS_PLOT_PATH = RESULTS_DIR / "loss_curve.png"
PREDICTION_PLOT_PATH = RESULTS_DIR / "prediction_plot.png"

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
SPLIT_COLUMN = "split"

RANDOM_SEED = 42
BATCH_SIZE = 2048
EPOCHS = 100
LEARNING_RATE = 1e-3
PATIENCE = 12
LR_PATIENCE = 5
MIN_LR = 1e-6


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    # Deterministic operations where supported. This is primarily useful
    # for reproducibility; CPU execution can still have small numerical
    # differences depending on the underlying libraries.
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Data loading and validation
# ---------------------------------------------------------------------------

def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"ACC-ready dataset not found:\n{DATA_PATH}"
        )

    required_columns = FEATURES + [
    TARGET,
    SPLIT_COLUMN,
    "source_file",
    "source_row",
    "Time",
    "target_time",
    "target_dt",
]

    print("=" * 72)
    print("Loading ACC-ready dataset")
    print("=" * 72)
    print(f"Dataset: {DATA_PATH}")

    df = pd.read_csv(
        DATA_PATH,
        usecols=required_columns,
        low_memory=False,
    )

    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df[required_columns].isna().any().any():
        missing = df[required_columns].isna().sum()
        raise ValueError(
            "Missing values detected in modeling columns:\n"
            f"{missing[missing > 0]}"
        )

    valid_splits = {"train", "validation", "test"}
    actual_splits = set(df[SPLIT_COLUMN].dropna().unique())
    if actual_splits != valid_splits:
        raise ValueError(
            f"Unexpected split values. Expected {valid_splits}, "
            f"found {actual_splits}"
        )

    # Explicit float32 conversion keeps memory use substantially lower than
    # float64 during TensorFlow training.
    df[FEATURES + [TARGET]] = df[FEATURES + [TARGET]].astype(
        np.float32,
        copy=False,
    )

    return df


def print_dataset_summary(df: pd.DataFrame) -> None:
    print(f"Total rows: {len(df):,}")

    counts = df[SPLIT_COLUMN].value_counts().reindex(
        ["train", "validation", "test"]
    )

    print("\nSplit counts:")
    for split_name, count in counts.items():
        print(f"  {split_name:10s}: {int(count):,}")

    print("\nFeatures:")
    for feature in FEATURES:
        print(f"  - {feature}")

    print(f"\nTarget: {TARGET}")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(input_dim: int) -> tf.keras.Model:
    inputs = tf.keras.Input(
        shape=(input_dim,),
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
        name="centralized_acc_dnn",
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    # Huber loss is a robust regression loss and is less sensitive to
    # occasional large trajectory errors than pure MSE.
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.Huber(),
        metrics=[
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
            tf.keras.metrics.RootMeanSquaredError(name="rmse"),
        ],
    )

    return model


# ---------------------------------------------------------------------------
# TensorFlow input pipeline
# ---------------------------------------------------------------------------

def make_tf_dataset(
    x: np.ndarray,
    y: np.ndarray,
    training: bool,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((x, y))

    if training:
        dataset = dataset.shuffle(
            buffer_size=min(len(x), 100_000),
            seed=RANDOM_SEED,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.batch(
        BATCH_SIZE,
        drop_remainder=False,
    )

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# ---------------------------------------------------------------------------
# Evaluation and artifacts
# ---------------------------------------------------------------------------

def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
        "mse": float(mse),
        "n_samples": int(len(y_true)),
    }


def save_loss_plot(history: tf.keras.callbacks.History) -> None:
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(HISTORY_PATH, index=False)

    plt.figure(figsize=(10, 6))
    plt.plot(history_df.index + 1, history_df["loss"], label="Training Loss")

    if "val_loss" in history_df.columns:
        plt.plot(
            history_df.index + 1,
            history_df["val_loss"],
            label="Validation Loss",
        )

    plt.xlabel("Epoch")
    plt.ylabel("Huber Loss")
    plt.title("Centralized ACC DNN Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_PATH, dpi=200)
    plt.close()


def save_prediction_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    # Plot a representative subset to keep the artifact compact.
    n_plot = min(10_000, len(y_true))

    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.choice(len(y_true), size=n_plot, replace=False)
    indices.sort()

    true_values = np.asarray(y_true).reshape(-1)[indices]
    pred_values = np.asarray(y_pred).reshape(-1)[indices]

    plt.figure(figsize=(10, 6))
    plt.plot(
        np.arange(n_plot),
        true_values,
        label="Actual Future SpaceGap",
        linewidth=1.0,
    )
    plt.plot(
        np.arange(n_plot),
        pred_values,
        label="Predicted Future SpaceGap",
        linewidth=1.0,
    )

    plt.xlabel("Test Sample Index (Representative Subset)")
    plt.ylabel("SpaceGap")
    plt.title("Centralized ACC DNN: Actual vs Predicted Future SpaceGap")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PREDICTION_PLOT_PATH, dpi=200)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    set_reproducibility(RANDOM_SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CENTRALIZED ACC DNN TRAINING")
    print("=" * 72)
    print(f"TensorFlow: {tf.__version__}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Maximum epochs: {EPOCHS}")
    print()

    # -----------------------------------------------------------------------
    # Load
    # -----------------------------------------------------------------------
    df = load_dataset()
    print_dataset_summary(df)

    # -----------------------------------------------------------------------
    # Split
    # -----------------------------------------------------------------------
    train_df = df[df[SPLIT_COLUMN] == "train"]
    validation_df = df[df[SPLIT_COLUMN] == "validation"]
    test_df = df[df[SPLIT_COLUMN] == "test"]

    x_train = train_df[FEATURES].to_numpy(dtype=np.float32)
    y_train = train_df[TARGET].to_numpy(dtype=np.float32)

    x_validation = validation_df[FEATURES].to_numpy(dtype=np.float32)
    y_validation = validation_df[TARGET].to_numpy(dtype=np.float32)

    x_test = test_df[FEATURES].to_numpy(dtype=np.float32)
    y_test = test_df[TARGET].to_numpy(dtype=np.float32)

    # -----------------------------------------------------------------------
    # Train-only normalization
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("Fitting StandardScaler on TRAINING DATA ONLY")
    print("=" * 72)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_validation = scaler.transform(x_validation).astype(np.float32)
    x_test = scaler.transform(x_test).astype(np.float32)

    joblib.dump(scaler, SCALER_PATH)

    # -----------------------------------------------------------------------
    # TensorFlow datasets
    # -----------------------------------------------------------------------
    train_dataset = make_tf_dataset(
        x_train,
        y_train,
        training=True,
    )

    validation_dataset = make_tf_dataset(
        x_validation,
        y_validation,
        training=False,
    )

    test_dataset = make_tf_dataset(
        x_test,
        y_test,
        training=False,
    )

    # -----------------------------------------------------------------------
    # Build model
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("MODEL ARCHITECTURE")
    print("=" * 72)

    model = build_model(len(FEATURES))
    model.summary()

    # -----------------------------------------------------------------------
    # Callbacks
    # -----------------------------------------------------------------------
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=LR_PATIENCE,
            min_lr=MIN_LR,
            verbose=1,
        ),
    ]

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("TRAINING")
    print("=" * 72)

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # Restore/save the best validation model explicitly.
    if MODEL_PATH.exists():
        model = tf.keras.models.load_model(MODEL_PATH)
    else:
        model.save(MODEL_PATH)

    # -----------------------------------------------------------------------
    # Test evaluation
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("TEST EVALUATION")
    print("=" * 72)

    keras_test_metrics = model.evaluate(
        test_dataset,
        verbose=1,
        return_dict=True,
    )

    y_pred = model.predict(
        test_dataset,
        verbose=1,
    ).reshape(-1)

    metrics = calculate_metrics(y_test, y_pred)

    metrics["keras_test_loss"] = float(keras_test_metrics["loss"])
    metrics["keras_test_mae"] = float(keras_test_metrics["mae"])
    metrics["keras_test_rmse"] = float(keras_test_metrics["rmse"])

    # Add dataset/model metadata for reproducibility.
    metrics["random_seed"] = RANDOM_SEED
    metrics["batch_size"] = BATCH_SIZE
    metrics["max_epochs"] = EPOCHS
    metrics["learning_rate"] = LEARNING_RATE
    metrics["feature_count"] = len(FEATURES)
    metrics["train_samples"] = int(len(train_df))
    metrics["validation_samples"] = int(len(validation_df))
    metrics["test_samples"] = int(len(test_df))

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    # -----------------------------------------------------------------------
    # Predictions
    # -----------------------------------------------------------------------
    predictions_df = test_df[
        [
            "source_file",
            "source_row",
            "Time",
            TARGET,
            "target_time",
            "target_dt",
        ]
    ].copy()

    predictions_df["predicted_future_space_gap"] = y_pred.astype(np.float32)
    predictions_df["absolute_error"] = np.abs(
        predictions_df[TARGET].to_numpy(dtype=np.float32) - y_pred
    )

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    save_loss_plot(history)
    save_prediction_plot(y_test, y_pred)

    # -----------------------------------------------------------------------
    # Configuration
    # -----------------------------------------------------------------------
    config = {
        "project": (
            "Cloud Assisted Federated Deep Neural Network Training Framework "
            "for Adaptive Cruise Control Optimization in Connected Vehicle "
            "Ecosystems"
        ),
        "stage": "centralized_baseline",
        "framework": "TensorFlow/Keras",
        "tensorflow_version": tf.__version__,
        "python_version": os.sys.version,
        "features": FEATURES,
        "target": TARGET,
        "target_definition": (
            "SpaceGap approximately 1.0 second after the current observation, "
            "matched by timestamp during preprocessing."
        ),
        "architecture": [
            {"layer": "Input", "units": len(FEATURES)},
            {"layer": "Dense", "units": 128, "activation": "relu"},
            {"layer": "Dropout", "rate": 0.20},
            {"layer": "Dense", "units": 64, "activation": "relu"},
            {"layer": "Dropout", "rate": 0.20},
            {"layer": "Dense", "units": 32, "activation": "relu"},
            {"layer": "Dense", "units": 1, "activation": "linear"},
        ],
        "loss": "Huber",
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "max_epochs": EPOCHS,
        "early_stopping_patience": PATIENCE,
        "reduce_lr_patience": LR_PATIENCE,
        "random_seed": RANDOM_SEED,
        "normalization": (
            "StandardScaler fitted on training split only; validation and "
            "test transformed using the fitted training scaler."
        ),
        "data_path": str(DATA_PATH),
        "model_path": str(MODEL_PATH),
        "scaler_path": str(SCALER_PATH),
    }

    with CONFIG_PATH.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    # -----------------------------------------------------------------------
    # Final report
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("CENTRALIZED ACC DNN COMPLETE")
    print("=" * 72)

    print(f"MAE :  {metrics['mae']:.6f}")
    print(f"RMSE:  {metrics['rmse']:.6f}")
    print(f"R²  :  {metrics['r2']:.6f}")

    print("\nArtifacts:")
    for path in [
        MODEL_PATH,
        SCALER_PATH,
        CONFIG_PATH,
        HISTORY_PATH,
        METRICS_PATH,
        PREDICTIONS_PATH,
        LOSS_PLOT_PATH,
        PREDICTION_PLOT_PATH,
    ]:
        print(f"  {path.relative_to(PROJECT_ROOT)}")

    print("\nNEXT STAGE:")
    print(
        "Use this centralized model as the baseline for simulated "
        "vehicle-client federated training with Flower/FedAvg."
    )


if __name__ == "__main__":
    main()

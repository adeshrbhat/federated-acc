
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(os.environ.get("ACC_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
DATASET = PROJECT_ROOT / "data" / "processed" / "acc_ready_dataset.csv"
OUT_ROOT = PROJECT_ROOT / "results" / "dashboard_experiments"

FEATURES = ["Velocity","Acceleration","SpaceGap","L_Approach","R_Approach","L_Adjacent","R_Adjacent"]
TARGET = "future_space_gap"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment-name", required=True)
    p.add_argument("--l1", type=int, default=128)
    p.add_argument("--l2", type=int, default=64)
    p.add_argument("--l3", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--patience", type=int, default=8)
    return p.parse_args()

def main():
    a = parse_args()
    if not DATASET.exists():
        raise FileNotFoundError(DATASET)
    if min(a.l1,a.l2,a.l3) <= 0 or not 0 <= a.dropout < 1:
        raise ValueError("Invalid architecture parameters.")
    if a.epochs < 1 or a.batch_size < 1 or a.learning_rate <= 0:
        raise ValueError("Invalid training parameters.")

    out = OUT_ROOT / a.experiment_name
    out.mkdir(parents=True, exist_ok=True)

    tf.keras.utils.set_random_seed(42)
    df = pd.read_csv(DATASET, usecols=FEATURES+[TARGET,"split"], low_memory=False)
    train = df[df["split"]=="train"]
    val = df[df["split"]=="validation"]
    test = df[df["split"]=="test"]

    x_train = train[FEATURES].to_numpy(np.float32)
    y_train = train[TARGET].to_numpy(np.float32)
    x_val = val[FEATURES].to_numpy(np.float32)
    y_val = val[TARGET].to_numpy(np.float32)
    x_test = test[FEATURES].to_numpy(np.float32)
    y_test = test[TARGET].to_numpy(np.float32)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_val = scaler.transform(x_val).astype(np.float32)
    x_test = scaler.transform(x_test).astype(np.float32)
    joblib.dump(scaler, out/"feature_scaler.joblib")

    inputs = tf.keras.Input(shape=(len(FEATURES),), name="acc_features")
    x = tf.keras.layers.Dense(a.l1, activation="relu")(inputs)
    x = tf.keras.layers.Dropout(a.dropout)(x)
    x = tf.keras.layers.Dense(a.l2, activation="relu")(x)
    x = tf.keras.layers.Dropout(a.dropout)(x)
    x = tf.keras.layers.Dense(a.l3, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="linear", name="future_space_gap")(x)
    model = tf.keras.Model(inputs, outputs, name="dashboard_custom_acc_dnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=a.learning_rate),
        loss=tf.keras.losses.Huber(),
        metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae"),
                  tf.keras.metrics.RootMeanSquaredError(name="rmse")]
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=a.patience, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=max(1, a.patience//2), min_lr=1e-6
        ),
        tf.keras.callbacks.CSVLogger(out/"training_log.csv"),
    ]

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val,y_val),
        epochs=a.epochs,
        batch_size=a.batch_size,
        shuffle=True,
        verbose=2,
        callbacks=callbacks,
    )

    pred = model.predict(x_test, batch_size=a.batch_size, verbose=0).reshape(-1)
    metrics = {
        "mae": float(mean_absolute_error(y_test,pred)),
        "rmse": float(mean_squared_error(y_test,pred)**0.5),
        "r2": float(r2_score(y_test,pred)),
    }
    model.save(out/"model.keras")
    pd.DataFrame(history.history).to_csv(out/"history.csv", index=False)
    pd.DataFrame([metrics]).to_csv(out/"metrics.csv", index=False)

    payload = {
        "experiment": "dashboard_custom_centralized",
        "experiment_name": a.experiment_name,
        "architecture": {"input_features": len(FEATURES), "l1":a.l1, "l2":a.l2, "l3":a.l3, "dropout":a.dropout},
        "training": {"epochs":a.epochs, "batch_size":a.batch_size, "learning_rate":a.learning_rate, "patience":a.patience},
        "test_samples": int(len(y_test)),
        **metrics,
        "model_path": str(out/"model.keras"),
        "scaler_path": str(out/"feature_scaler.joblib"),
    }
    (out/"final_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))

if __name__ == "__main__":
    main()

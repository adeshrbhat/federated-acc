from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from flwr.app import ArrayRecord, Context, MetricRecord
from flwr.serverapp import ServerApp
from flwr.serverapp.strategy import FedAvg

from src.federated.task import (
    FEATURES,
    TARGET,
    build_model,
    load_scaler,
    regression_metrics,
)


PROJECT_ROOT = Path(
    os.environ.get(
        "ACC_PROJECT_ROOT",
        Path(__file__).resolve().parents[2],
    )
)

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "acc_ready_dataset.csv"
RESULTS_DIR = Path(
    os.environ.get(
        "ACC_RESULTS_DIR",
        str(PROJECT_ROOT / "results" / "federated"),
    )
).resolve()
MODEL_PATH = Path(
    os.environ.get(
        "ACC_MODEL_PATH",
        str(PROJECT_ROOT / "models" / "federated_global_acc_dnn.keras"),
    )
).resolve()

METRICS_CSV_PATH = RESULTS_DIR / "round_metrics.csv"
METRICS_JSON_PATH = RESULTS_DIR / "final_metrics.json"


def load_global_test_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"ACC dataset not found: {DATA_PATH}"
        )

    columns = FEATURES + [TARGET, "split"]

    df = pd.read_csv(
        DATA_PATH,
        usecols=columns,
        low_memory=False,
    )

    if df[columns].isna().any().any():
        raise ValueError(
            "Missing values found in global evaluation dataset."
        )

    test_df = df[df["split"] == "test"].copy()

    if test_df.empty:
        raise ValueError("Global test set is empty.")

    x_test = test_df[FEATURES].to_numpy(
        dtype=np.float32
    )

    y_test = test_df[TARGET].to_numpy(
        dtype=np.float32
    )

    scaler = load_scaler()

    x_test = scaler.transform(
        x_test
    ).astype(np.float32)

    print("[SERVER] Global test data loaded:")
    print(f"[SERVER] Test samples: {len(x_test)}")
    print(f"[SERVER] Test features: {len(FEATURES)}")
    print(
        "[SERVER] Feature scaling: "
        "centralized training scaler"
    )

    return x_test, y_test


def evaluate_global_model(
    arrays: ArrayRecord,
    x_test: np.ndarray,
    y_test: np.ndarray,
    learning_rate: float,
    server_round: int,
) -> MetricRecord:

    model = build_model(
        learning_rate=learning_rate
    )

    model.set_weights(
        arrays.to_numpy_ndarrays()
    )

    predictions = model.predict(
        x_test,
        batch_size=2048,
        verbose=0,
    ).reshape(-1)

    metrics = regression_metrics(
        y_test,
        predictions,
    )

    mae = float(metrics["mae"])
    rmse = float(metrics["rmse"])
    r2 = float(metrics["r2"])

    print(
        f"[SERVER TEST] "
        f"round={server_round} "
        f"MAE={mae:.6f} "
        f"RMSE={rmse:.6f} "
        f"R2={r2:.6f}"
    )

    return MetricRecord(
        {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "num-examples": int(len(x_test)),
        }
    )


app = ServerApp()


@app.main()
def main(grid, context: Context):

    expected_num_clients = int(
        context.run_config["expected-num-clients"]
    )

    num_rounds = int(
        context.run_config["num-server-rounds"]
    )

    fraction_train = float(
        context.run_config["fraction-train"]
    )

    fraction_evaluate = float(
        context.run_config["fraction-evaluate"]
    )

    learning_rate = float(
        context.run_config["learning-rate"]
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    x_test, y_test = load_global_test_data()

    initial_model = build_model(
        learning_rate=learning_rate
    )

    initial_arrays = ArrayRecord(
        initial_model.get_weights()
    )


    def evaluate_fn(
        server_round: int,
        arrays: ArrayRecord,
    ) -> MetricRecord:

        return evaluate_global_model(
            arrays=arrays,
            x_test=x_test,
            y_test=y_test,
            learning_rate=learning_rate,
            server_round=server_round,
        )


    strategy = FedAvg(
        fraction_train=fraction_train,
        fraction_evaluate=fraction_evaluate,
        min_train_nodes=expected_num_clients,
        min_evaluate_nodes=expected_num_clients,
        min_available_nodes=expected_num_clients,
        weighted_by_key="num-examples",
    )


    print("=" * 72)
    print("FEDERATED ACC DNN - FEDAVG")
    print("=" * 72)
    print(f"Simulated clients: {expected_num_clients}")
    print(f"Communication rounds: {num_rounds}")
    print(
        f"Client participation (train): "
        f"{fraction_train:.2f}"
    )
    print(
        f"Client participation (evaluate): "
        f"{fraction_evaluate:.2f}"
    )
    print(f"Learning rate: {learning_rate}")
    print("=" * 72)


    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        num_rounds=num_rounds,
        evaluate_fn=evaluate_fn,
    )


    round_metrics = []

    server_metrics = getattr(
        result,
        "evaluate_metrics_serverapp",
        None,
    )

    if server_metrics:

        for round_number, metric_record in sorted(
            server_metrics.items()
        ):

            round_metrics.append(
                {
                    "round": int(round_number),
                    "mae": float(
                        metric_record["mae"]
                    ),
                    "rmse": float(
                        metric_record["rmse"]
                    ),
                    "r2": float(
                        metric_record["r2"]
                    ),
                    "num-examples": int(
                        metric_record["num-examples"]
                    ),
                }
            )


    if round_metrics:

        metrics_df = pd.DataFrame(
            round_metrics
        )

        metrics_df = metrics_df.sort_values(
            "round"
        )

        metrics_df.to_csv(
            METRICS_CSV_PATH,
            index=False,
        )

        print(
            "[SERVER] Round metrics saved to: "
            f"{METRICS_CSV_PATH}"
        )

    else:

        print(
            "[SERVER] WARNING: "
            "No server evaluation metrics were collected."
        )


    final_model = build_model(
        learning_rate=learning_rate
    )

    final_model.set_weights(
        result.arrays.to_numpy_ndarrays()
    )

    final_model.save(
        MODEL_PATH
    )

    print(
        "[SERVER] Final global model saved to: "
        f"{MODEL_PATH}"
    )


    final_metrics = {
        "experiment": "FedAvg ACC DNN",
        "num_clients": expected_num_clients,
        "num_rounds": num_rounds,
        "fraction_train": fraction_train,
        "fraction_evaluate": fraction_evaluate,
        "learning_rate": learning_rate,
        "test_samples": len(x_test),
        "features": FEATURES,
        "target": TARGET,
        "round_metrics": round_metrics,
        "final_model": str(MODEL_PATH),
        "round_metrics_csv": str(
            METRICS_CSV_PATH
        ),
    }


    if round_metrics:

        final_metrics["final"] = (
            round_metrics[-1]
        )


    with open(
        METRICS_JSON_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            final_metrics,
            f,
            indent=2,
        )


    print(
        "[SERVER] Federated metrics metadata saved to: "
        f"{METRICS_JSON_PATH}"
    )

    print("=" * 72)
    print("FEDERATED TRAINING COMPLETED")
    print("=" * 72)

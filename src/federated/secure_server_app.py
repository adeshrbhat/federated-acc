from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from flwr.app import ArrayRecord, Context
from flwr.serverapp import ServerApp

from src.federated.task import (
    FEATURES,
    TARGET,
    build_model,
    load_scaler,
    regression_metrics,
)

from src.federated.secure_strategy import SecureFedAvg


# ============================================================
# PROJECT PATH RESOLUTION
# ============================================================

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_project_root(context: Context) -> Path:
    """
    Resolve the actual project root.

    Priority:
    1. Flower run configuration: project-root
    2. ACC_PROJECT_ROOT environment variable
    3. Location of this source file
    """

    configured_root = context.run_config.get("project-root")

    if configured_root:
        root = Path(str(configured_root)).expanduser().resolve()
    else:
        import os

        root = Path(
            os.environ.get(
                "ACC_PROJECT_ROOT",
                str(DEFAULT_PROJECT_ROOT),
            )
        ).resolve()

    if not root.exists():
        raise FileNotFoundError(
            f"Configured project root does not exist: {root}"
        )

    return root


# ============================================================
# DATA LOADING
# ============================================================

def load_global_test_data(
    data_path: Path,
    scaler_path: Path,
):
    """
    Load the official global test split using the centralized
    feature scaler.
    """

    if not data_path.exists():
        raise FileNotFoundError(
            f"Processed ACC dataset not found: {data_path}"
        )

    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Feature scaler not found: {scaler_path}"
        )

    print(f"Loading dataset: {data_path}")

    df = pd.read_csv(data_path)

    if "split" not in df.columns:
        raise ValueError(
            "Processed dataset does not contain the required "
            "'split' column."
        )

    test_df = df[df["split"] == "test"].copy()

    if test_df.empty:
        raise ValueError(
            "The processed dataset contains no rows with split='test'."
        )

    missing_features = [
        column
        for column in FEATURES
        if column not in test_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required feature columns: {missing_features}"
        )

    if TARGET not in test_df.columns:
        raise ValueError(
            f"Missing target column: {TARGET}"
        )

    X_test = test_df[FEATURES].to_numpy(dtype=np.float32)
    y_test = test_df[TARGET].to_numpy(dtype=np.float32)

    if np.isnan(X_test).any():
        raise ValueError("X_test contains NaN values.")

    if np.isnan(y_test).any():
        raise ValueError("y_test contains NaN values.")

    scaler = load_scaler(scaler_path)

    X_test = scaler.transform(X_test).astype(np.float32)

    return X_test, y_test


# ============================================================
# SERVER-SIDE EVALUATION
# ============================================================

def evaluate_global_model(model, X_test, y_test):
    """
    Evaluate the current global ACC model on the official
    global test dataset.
    """

    predictions = model.predict(
        X_test,
        batch_size=2048,
        verbose=0,
    ).reshape(-1)

    metrics = regression_metrics(
        y_test,
        predictions,
    )

    return metrics, predictions


# ============================================================
# SECURE FEDAVG STRATEGY
# ============================================================

class ServerEvaluatedSecureFedAvg(SecureFedAvg):
    """
    SecureFedAvg with server-side evaluation after every round.

    Client updates are securely aggregated first.
    The resulting global model is then evaluated against the
    official global test set.
    """

    def __init__(
        self,
        model,
        X_test,
        y_test,
        secure_num_clients,
        secure_seed=42,
        **kwargs,
    ):
        super().__init__(
            secure_aggregation_seed=secure_seed,
            **kwargs,
        )

        self.secure_num_clients = int(secure_num_clients)

        self.model = model
        self.X_test = X_test
        self.y_test = y_test

        self.round_metrics = []

    def aggregate_train(
        self,
        server_round,
        replies,
    ):
        """
        Securely aggregate client updates and evaluate the
        resulting global model.
        """

        result = super().aggregate_train(
            server_round,
            replies,
        )

        if result is None:
            return None

        # --------------------------------------------------------
        # Extract aggregated global arrays
        # --------------------------------------------------------

        aggregated_arrays = result[0]

        if aggregated_arrays is not None:
            arrays = aggregated_arrays.to_numpy_ndarrays()

            self.model.set_weights(arrays)

            metrics, _ = evaluate_global_model(
                self.model,
                self.X_test,
                self.y_test,
            )

            row = {
                "round": int(server_round),
                "mae": float(metrics["mae"]),
                "rmse": float(metrics["rmse"]),
                "r2": float(metrics["r2"]),
            }

            self.round_metrics.append(row)

            print(
                "\n[SECURE SERVER EVALUATION] "
                f"Round {server_round}: "
                f"MAE={row['mae']:.6f}, "
                f"RMSE={row['rmse']:.6f}, "
                f"R2={row['r2']:.6f}"
            )

        return result


# ============================================================
# FLOWER SERVER APP
# ============================================================

app = ServerApp()


@app.main()
def main(grid, context: Context):

    # ========================================================
    # PROJECT ROOT
    # ========================================================

    project_root = get_project_root(context)

    # ========================================================
    # CONFIGURATION
    # ========================================================

    num_rounds = int(
        context.run_config.get(
            "num-server-rounds",
            3,
        )
    )

    expected_clients = int(
        context.run_config.get(
            "expected-num-clients",
            10,
        )
    )

    fraction_train = float(
        context.run_config.get(
            "fraction-train",
            1.0,
        )
    )

    fraction_evaluate = float(
        context.run_config.get(
            "fraction-evaluate",
            1.0,
        )
    )

    learning_rate = float(
        context.run_config.get(
            "learning-rate",
            0.001,
        )
    )

    secure_seed = int(
        context.run_config.get(
            "secure-seed",
            42,
        )
    )

    experiment_name = str(
        context.run_config.get(
            "experiment-name",
            "secure_federated",
        )
    )

    # ========================================================
    # RUNTIME PATHS
    # ========================================================

    data_path = (
        project_root
        / "data"
        / "processed"
        / "acc_ready_dataset.csv"
    )

    scaler_path = (
        project_root
        / "data" / "clients"
        / "acc_feature_scaler.joblib"
    )

    results_dir = (
        project_root
        / "results"
        / "secure_federated"
        / experiment_name
    )

    model_path = (
        results_dir
        / "secure_federated_global_acc_dnn.keras"
    )

    # ========================================================
    # CREATE DIRECTORIES
    # ========================================================

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # DISPLAY CONFIGURATION
    # ========================================================

    print("\n" + "=" * 70)
    print("SECURE FEDERATED ACC TRAINING")
    print("=" * 70)

    print(f"Project root       : {project_root}")
    print(f"Dataset            : {data_path}")
    print(f"Scaler             : {scaler_path}")
    print(f"Results directory  : {results_dir}")
    print(f"Model path         : {model_path}")
    print(f"Clients            : {expected_clients}")
    print(f"Rounds             : {num_rounds}")
    print(f"Learning rate      : {learning_rate}")
    print(f"Secure seed        : {secure_seed}")
    print(f"Experiment         : {experiment_name}")

    # ========================================================
    # VALIDATE CONFIGURATION
    # ========================================================

    if expected_clients < 2:
        raise ValueError(
            "Secure aggregation requires at least 2 clients."
        )

    if num_rounds < 1:
        raise ValueError(
            "num-server-rounds must be at least 1."
        )

    if not 0.0 < fraction_train <= 1.0:
        raise ValueError(
            "fraction-train must be between 0 and 1."
        )

    if not 0.0 < fraction_evaluate <= 1.0:
        raise ValueError(
            "fraction-evaluate must be between 0 and 1."
        )

    # ========================================================
    # LOAD GLOBAL TEST DATA
    # ========================================================

    print("\nLoading global test data...")

    X_test, y_test = load_global_test_data(
        data_path=data_path,
        scaler_path=scaler_path,
    )

    print(
        f"Global test samples: {len(y_test)}"
    )

    # ========================================================
    # BUILD INITIAL MODEL
    # ========================================================

    print("\nBuilding initial ACC DNN...")

    initial_model = build_model(
        learning_rate=learning_rate,
    )

    initial_arrays = ArrayRecord(
        initial_model.get_weights()
    )

    # ========================================================
    # INITIAL EVALUATION
    # ========================================================

    initial_metrics, _ = evaluate_global_model(
        initial_model,
        X_test,
        y_test,
    )

    print(
        "\nInitial global model:"
        f" MAE={initial_metrics['mae']:.6f},"
        f" RMSE={initial_metrics['rmse']:.6f},"
        f" R2={initial_metrics['r2']:.6f}"
    )

    # ========================================================
    # CREATE SECURE FEDAVG STRATEGY
    # ========================================================

    strategy = ServerEvaluatedSecureFedAvg(
        model=initial_model,
        X_test=X_test,
        y_test=y_test,
        secure_num_clients=expected_clients,
        secure_seed=secure_seed,

        fraction_train=fraction_train,
        fraction_evaluate=fraction_evaluate,

        min_train_nodes=expected_clients,
        min_evaluate_nodes=expected_clients,
        min_available_nodes=expected_clients,

        weighted_by_key="num-examples",
    )

    # ========================================================
    # START FLOWER TRAINING
    # ========================================================

    print("\nStarting secure federated training...")

    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        num_rounds=num_rounds,
    )

    # ========================================================
    # CHECK RESULT
    # ========================================================

    if result is None:
        raise RuntimeError(
            "Flower secure federated training returned no result."
        )

    if result.arrays is None:
        raise RuntimeError(
            "Flower training completed without aggregated arrays."
        )

    # ========================================================
    # FINAL MODEL
    # ========================================================

    final_arrays = result.arrays

    final_weights = (
        final_arrays.to_numpy_ndarrays()
    )

    initial_model.set_weights(
        final_weights
    )

    initial_model.save(
        model_path
    )

    # ========================================================
    # FINAL EVALUATION
    # ========================================================

    final_metrics, _ = evaluate_global_model(
        initial_model,
        X_test,
        y_test,
    )

    # ========================================================
    # DISPLAY FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 70)
    print("SECURE FEDERATED TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"Final MAE : {final_metrics['mae']:.6f}"
    )

    print(
        f"Final RMSE: {final_metrics['rmse']:.6f}"
    )

    print(
        f"Final R2  : {final_metrics['r2']:.6f}"
    )

    print(
        f"Model saved to: {model_path}"
    )

    # ========================================================
    # SAVE ROUND METRICS
    # ========================================================

    round_metrics = strategy.round_metrics

    if round_metrics:

        metrics_df = pd.DataFrame(
            round_metrics
        )

        round_metrics_path = (
            results_dir
            / "round_metrics.csv"
        )

        metrics_df.to_csv(
            round_metrics_path,
            index=False,
        )

        print(
            f"Round metrics saved to: "
            f"{round_metrics_path}"
        )

    # ========================================================
    # SAVE FINAL METRICS JSON
    # ========================================================

    final_output = {
        "experiment": "secure_federated_acc",

        "project_root": str(project_root),

        "experiment_name": experiment_name,

        "num_clients": expected_clients,

        "num_rounds": num_rounds,

        "secure_aggregation": True,

        "secure_aggregation_seed": secure_seed,

        "weighted_by": "num-examples",

        "test_samples": int(
            len(y_test)
        ),

        "mae": float(
            final_metrics["mae"]
        ),

        "rmse": float(
            final_metrics["rmse"]
        ),

        "r2": float(
            final_metrics["r2"]
        ),

        "model_path": str(
            model_path
        ),
    }

    final_metrics_path = (
        results_dir
        / "final_metrics.json"
    )

    with open(
        final_metrics_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            final_output,
            f,
            indent=2,
        )

    print(
        f"Metrics saved to: "
        f"{final_metrics_path}"
    )

    print("=" * 70)

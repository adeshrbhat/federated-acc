"""
Standalone secure federated ACC experiment.

Purpose
-------
This runner bypasses the Flower SuperLink/SuperNode runtime for the protected
research experiment. It preserves the same ACC DNN, client partitions,
training hyperparameters, example-weighted FedAvg rule, and validated
pairwise-mask secure aggregation prototype.

It does NOT replace the existing Flower baseline or SecureFedAvg code.

Default experiment:
    10 simulated vehicle clients x 1 round
    DP disabled
    local epochs = 1
    batch size = 2048
    learning rate = 0.001

Artifacts:
    results/secure_federated/manual_10client_1round/
        secure_federated_global_acc_dnn.keras
        round_metrics.csv
        final_metrics.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path


# ======================================================================
# PROJECT ROOT
# ======================================================================

# Make the actual project root authoritative before importing project modules.
PROJECT_ROOT = Path(
    os.environ.get(
        "ACC_PROJECT_ROOT",
        Path(__file__).resolve().parents[2],
    )
).resolve()

os.environ["ACC_PROJECT_ROOT"] = str(PROJECT_ROOT)

# When this file is executed directly, Python normally places
# src/security on sys.path rather than the project root.
# Add the project root explicitly so imports such as
# `from src.federated.task import ...` work reliably.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ======================================================================
# TENSORFLOW ENVIRONMENT
# ======================================================================

# Keep TensorFlow resource use predictable on Windows.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


# ======================================================================
# THIRD-PARTY IMPORTS
# ======================================================================

import numpy as np
import pandas as pd
import tensorflow as tf


# ======================================================================
# PROJECT IMPORTS
# ======================================================================

from src.federated.task import (
    FEATURES,
    TARGET,
    build_model,
    load_client_data,
    regression_metrics,
)

from src.security.differential_privacy import (
    DifferentialPrivacy,
    DifferentialPrivacyConfig,
)

from src.security.secure_aggregation import (
    SecureAggregation,
    SecureAggregationConfig,
)


# ======================================================================
# DEFAULT CONFIGURATION
# ======================================================================

DEFAULT_CLIENTS = 10
DEFAULT_ROUNDS = 1
DEFAULT_LOCAL_EPOCHS = 1
DEFAULT_BATCH_SIZE = 2048
DEFAULT_LEARNING_RATE = 0.001

DEFAULT_SECURE_SEED = 42
DEFAULT_DP_SEED = 42


# ======================================================================
# ARGUMENT PARSING
# ======================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone secure federated ACC experiment"
    )

    parser.add_argument(
        "--clients",
        type=int,
        default=DEFAULT_CLIENTS,
        help="Number of simulated vehicle clients (2-10)",
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=DEFAULT_ROUNDS,
        help="Number of federated rounds",
    )

    parser.add_argument(
        "--local-epochs",
        type=int,
        default=DEFAULT_LOCAL_EPOCHS,
        help="Local training epochs per client",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Local training batch size",
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help="Local optimizer learning rate",
    )

    parser.add_argument(
        "--secure-seed",
        type=int,
        default=DEFAULT_SECURE_SEED,
        help="Seed for secure aggregation pairwise masks",
    )

    parser.add_argument(
        "--dp",
        action="store_true",
        help="Enable update-level differential privacy prototype",
    )

    parser.add_argument(
        "--dp-clipping-norm",
        type=float,
        default=1.0,
        help="DP update clipping norm",
    )

    parser.add_argument(
        "--dp-noise-multiplier",
        type=float,
        default=0.5,
        help="DP Gaussian noise multiplier",
    )

    parser.add_argument(
        "--dp-seed",
        type=int,
        default=DEFAULT_DP_SEED,
        help="Base seed for DP noise",
    )

    parser.add_argument(
        "--experiment-name",
        default=None,
        help="Output folder name under results/secure_federated/",
    )

    return parser.parse_args()


# ======================================================================
# ARGUMENT AND DATA VALIDATION
# ======================================================================

def validate_args(args: argparse.Namespace) -> None:

    if not 2 <= args.clients <= 10:
        raise ValueError(
            "clients must be between 2 and 10"
        )

    if args.rounds < 1:
        raise ValueError(
            "rounds must be >= 1"
        )

    if args.local_epochs < 1:
        raise ValueError(
            "local-epochs must be >= 1"
        )

    if args.batch_size < 1:
        raise ValueError(
            "batch-size must be >= 1"
        )

    if args.learning_rate <= 0:
        raise ValueError(
            "learning-rate must be > 0"
        )

    if args.dp_clipping_norm <= 0:
        raise ValueError(
            "dp-clipping-norm must be > 0"
        )

    if args.dp_noise_multiplier < 0:
        raise ValueError(
            "dp-noise-multiplier must be >= 0"
        )

    clients_dir = (
        PROJECT_ROOT
        / "data"
        / "clients"
    )

    for client_id in range(args.clients):

        client_dir = (
            clients_dir
            / f"client_{client_id + 1:02d}"
        )

        for split in ("train", "validation"):

            path = (
                client_dir
                / f"{split}.csv"
            )

            if not path.exists():
                raise FileNotFoundError(
                    f"Missing client data: {path}"
                )

    scaler_path = (
        PROJECT_ROOT
        / "data" / "clients"
        / "acc_feature_scaler.joblib"
    )

    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Missing centralized scaler: {scaler_path}"
        )

    dataset_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "acc_ready_dataset.csv"
    )

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Missing ACC dataset: {dataset_path}"
        )


# ======================================================================
# GLOBAL TEST DATA
# ======================================================================

def load_global_test_data() -> tuple[np.ndarray, np.ndarray]:

    dataset_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "acc_ready_dataset.csv"
    )

    df = pd.read_csv(
        dataset_path,
        usecols=FEATURES + [TARGET, "split"],
        low_memory=False,
    )

    test_df = df[
        df["split"] == "test"
    ].copy()

    if test_df.empty:
        raise ValueError(
            "Global test split is empty."
        )

    x_test = test_df[
        FEATURES
    ].to_numpy(
        dtype=np.float32
    )

    y_test = test_df[
        TARGET
    ].to_numpy(
        dtype=np.float32
    )

    from src.federated.task import load_scaler

    scaler = load_scaler()

    x_test = scaler.transform(
        x_test
    ).astype(
        np.float32
    )

    return x_test, y_test


# ======================================================================
# MODEL EVALUATION
# ======================================================================

def evaluate_weights(
    weights: list[np.ndarray],
    x_test: np.ndarray,
    y_test: np.ndarray,
    learning_rate: float,
) -> dict[str, float]:

    model = build_model(
        learning_rate=learning_rate
    )

    model.set_weights(
        weights
    )

    predictions = model.predict(
        x_test,
        batch_size=2048,
        verbose=0,
    ).reshape(-1)

    return {
        key: float(value)
        for key, value in regression_metrics(
            y_test,
            predictions,
        ).items()
    }


# ======================================================================
# WEIGHT UTILITIES
# ======================================================================

def copy_weights(
    weights: list[np.ndarray],
) -> list[np.ndarray]:

    return [
        np.asarray(
            weight,
            dtype=np.float32,
        ).copy()
        for weight in weights
    ]


# ======================================================================
# DIFFERENTIAL PRIVACY
# ======================================================================

def apply_dp_to_update(
    global_weights: list[np.ndarray],
    local_weights: list[np.ndarray],
    clipping_norm: float,
    noise_multiplier: float,
    seed: int,
) -> tuple[
    list[np.ndarray],
    float,
    float,
]:

    update = [
        np.asarray(
            local,
            dtype=np.float32,
        )
        - np.asarray(
            global_weight,
            dtype=np.float32,
        )
        for global_weight, local in zip(
            global_weights,
            local_weights,
        )
    ]

    dp = DifferentialPrivacy(
        DifferentialPrivacyConfig(
            clipping_norm=clipping_norm,
            noise_multiplier=noise_multiplier,
            seed=seed,
        )
    )

    update_norm = float(
        dp.update_l2_norm(
            update
        )
    )

    clipping_coefficient = float(
        dp.clipping_coefficient(
            update
        )
    )

    private_update = dp.privatize_update(
        update
    )

    transmitted_weights = [
        (
            np.asarray(
                global_weight,
                dtype=np.float32,
            )
            + np.asarray(
                delta,
                dtype=np.float32,
            )
        ).astype(
            np.float32
        )
        for global_weight, delta in zip(
            global_weights,
            private_update,
        )
    ]

    return (
        transmitted_weights,
        update_norm,
        clipping_coefficient,
    )


# ======================================================================
# SECURE AGGREGATION VERIFICATION
# ======================================================================

def relative_error(
    a: list[np.ndarray],
    b: list[np.ndarray],
) -> float:

    numerator = 0.0
    denominator = 0.0

    for x, y in zip(a, b):

        dx = np.asarray(
            x,
            dtype=np.float64,
        )

        dy = np.asarray(
            y,
            dtype=np.float64,
        )

        numerator += float(
            np.sum(
                (dx - dy) ** 2
            )
        )

        denominator += float(
            np.sum(
                dy ** 2
            )
        )

    numerator = float(
        np.sqrt(numerator)
    )

    denominator = float(
        np.sqrt(denominator)
    )

    if denominator == 0.0:
        return numerator

    return numerator / denominator


def plain_sum(
    updates: list[list[np.ndarray]],
) -> list[np.ndarray]:

    if not updates:
        raise ValueError(
            "No updates supplied."
        )

    result = [
        np.zeros_like(
            tensor,
            dtype=np.float32,
        )
        for tensor in updates[0]
    ]

    for client_update in updates:

        for index, tensor in enumerate(
            client_update
        ):

            result[index] += np.asarray(
                tensor,
                dtype=np.float32,
            )

    return result


def secure_sum(
    updates: list[list[np.ndarray]],
    num_clients: int,
    seed: int,
) -> list[np.ndarray]:

    aggregator = SecureAggregation(
        SecureAggregationConfig(
            num_clients=num_clients,
            seed=seed,
        )
    )

    return aggregator.secure_aggregate(
        updates
    )


# ======================================================================
# LOCAL CLIENT TRAINING
# ======================================================================

def train_one_client(
    client_id: int,
    global_weights: list[np.ndarray],
    round_number: int,
    args: argparse.Namespace,
) -> tuple[
    list[np.ndarray],
    int,
    float,
    float,
    float,
]:

    tf.keras.backend.clear_session()

    # Reproducible but client/round-specific training randomness.
    tf.keras.utils.set_random_seed(
        42
        + (
            round_number
            * 1000
        )
        + client_id
    )

    x_train, y_train = load_client_data(
        client_id,
        "train",
    )

    model = build_model(
        learning_rate=args.learning_rate,
    )

    model.set_weights(
        global_weights
    )

    history = model.fit(
        x_train,
        y_train,
        epochs=args.local_epochs,
        batch_size=args.batch_size,
        shuffle=True,
        verbose=0,
    )

    local_weights = model.get_weights()

    train_loss = float(
        history.history["loss"][-1]
    )

    train_mae = float(
        history.history["mae"][-1]
    )

    train_rmse = float(
        history.history["rmse"][-1]
    )

    if args.dp:

        # Client-specific deterministic seed for reproducibility.
        dp_seed = (
            int(args.dp_seed)
            + (
                round_number
                * 1000
            )
            + client_id
        )

        (
            transmitted_weights,
            update_norm,
            clipping_coefficient,
        ) = apply_dp_to_update(
            global_weights=global_weights,
            local_weights=local_weights,
            clipping_norm=args.dp_clipping_norm,
            noise_multiplier=args.dp_noise_multiplier,
            seed=dp_seed,
        )

    else:

        transmitted_weights = copy_weights(
            local_weights
        )

        update_norm = 0.0
        clipping_coefficient = 1.0

    num_examples = int(
        len(x_train)
    )

    del x_train
    del y_train
    del model
    del local_weights

    gc.collect()

    return (
        transmitted_weights,
        num_examples,
        train_loss,
        train_mae,
        train_rmse,
    )


# ======================================================================
# MAIN EXPERIMENT
# ======================================================================

def run_experiment(
    args: argparse.Namespace,
) -> None:

    validate_args(
        args
    )

    if args.experiment_name:

        experiment_name = (
            args.experiment_name
        )

    else:

        privacy_suffix = (
            f"dp_"
            f"{str(args.dp_noise_multiplier).replace('.', '_')}"
            if args.dp
            else "no_dp"
        )

        experiment_name = (
            f"manual_"
            f"{args.clients}client_"
            f"{args.rounds}round_"
            f"{privacy_suffix}"
        )

    results_dir = (
        PROJECT_ROOT
        / "results"
        / "secure_federated"
        / experiment_name
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        results_dir
        / "secure_federated_global_acc_dnn.keras"
    )

    round_metrics_path = (
        results_dir
        / "round_metrics.csv"
    )

    final_metrics_path = (
        results_dir
        / "final_metrics.json"
    )

    print(
        "=" * 78
    )

    print(
        "STANDALONE SECURE FEDERATED ACC EXPERIMENT"
    )

    print(
        "=" * 78
    )

    print(
        f"Project root       : {PROJECT_ROOT}"
    )

    print(
        f"Simulated clients  : {args.clients}"
    )

    print(
        f"Rounds             : {args.rounds}"
    )

    print(
        f"Local epochs       : {args.local_epochs}"
    )

    print(
        f"Batch size         : {args.batch_size}"
    )

    print(
        f"Learning rate      : {args.learning_rate}"
    )

    print(
        "Secure aggregation : pairwise additive masking"
    )

    print(
        f"Secure seed        : {args.secure_seed}"
    )

    print(
        f"DP enabled         : {args.dp}"
    )

    if args.dp:

        print(
            f"DP clipping norm   : "
            f"{args.dp_clipping_norm}"
        )

        print(
            f"DP noise multiplier: "
            f"{args.dp_noise_multiplier}"
        )

        print(
            f"DP seed            : "
            f"{args.dp_seed}"
        )

    print(
        f"Results directory  : {results_dir}"
    )

    print(
        "=" * 78
    )

    # ------------------------------------------------------------------
    # GLOBAL TEST DATA
    # ------------------------------------------------------------------

    x_test, y_test = (
        load_global_test_data()
    )

    print(
        f"Global test samples: {len(y_test)}"
    )

    # ------------------------------------------------------------------
    # INITIAL GLOBAL MODEL
    # ------------------------------------------------------------------

    tf.keras.utils.set_random_seed(
        42
    )

    initial_model = build_model(
        learning_rate=args.learning_rate,
    )

    global_weights = copy_weights(
        initial_model.get_weights()
    )

    initial_metrics = evaluate_weights(
        global_weights,
        x_test,
        y_test,
        args.learning_rate,
    )

    print(
        "Initial model      : "
        f"MAE={initial_metrics['mae']:.6f} "
        f"RMSE={initial_metrics['rmse']:.6f} "
        f"R2={initial_metrics['r2']:.6f}"
    )

    all_round_metrics: list[
        dict[str, object]
    ] = []

    experiment_start = (
        time.perf_counter()
    )

    # ==================================================================
    # FEDERATED ROUNDS
    # ==================================================================

    for round_number in range(
        1,
        args.rounds + 1,
    ):

        round_start = (
            time.perf_counter()
        )

        print()
        print(
            "-" * 78
        )

        print(
            f"ROUND {round_number}/{args.rounds}"
        )

        print(
            "-" * 78
        )

        client_weights: list[
            list[np.ndarray]
        ] = []

        client_examples: list[
            int
        ] = []

        train_losses: list[
            float
        ] = []

        train_maes: list[
            float
        ] = []

        train_rmses: list[
            float
        ] = []

        # --------------------------------------------------------------
        # LOCAL CLIENT TRAINING
        # --------------------------------------------------------------

        for client_id in range(
            args.clients
        ):

            print(
                f"[Client "
                f"{client_id + 1:02d}/"
                f"{args.clients}] "
                "loading local data and training..."
            )

            (
                transmitted_weights,
                num_examples,
                train_loss,
                train_mae,
                train_rmse,
            ) = train_one_client(
                client_id=client_id,
                global_weights=global_weights,
                round_number=round_number,
                args=args,
            )

            client_weights.append(
                transmitted_weights
            )

            client_examples.append(
                num_examples
            )

            train_losses.append(
                train_loss
            )

            train_maes.append(
                train_mae
            )

            train_rmses.append(
                train_rmse
            )

            print(
                f"[Client "
                f"{client_id + 1:02d}] "
                f"examples={num_examples} "
                f"loss={train_loss:.6f} "
                f"MAE={train_mae:.6f} "
                f"RMSE={train_rmse:.6f}"
            )

        # --------------------------------------------------------------
        # EXAMPLE-WEIGHTED FEDAVG UPDATE
        # --------------------------------------------------------------

        total_examples = float(
            sum(client_examples)
        )

        if total_examples <= 0:

            raise RuntimeError(
                "Total client examples must be positive."
            )

        weighted_updates: list[
            list[np.ndarray]
        ] = []

        for weights, examples in zip(
            client_weights,
            client_examples,
        ):

            fraction = (
                float(examples)
                / total_examples
            )

            update = [
                (
                    np.asarray(
                        client_weight,
                        dtype=np.float32,
                    )
                    - np.asarray(
                        global_weight,
                        dtype=np.float32,
                    )
                ).astype(
                    np.float32
                )
                for global_weight,
                client_weight in zip(
                    global_weights,
                    weights,
                )
            ]

            weighted_updates.append(
                [
                    (
                        fraction
                        * delta
                    ).astype(
                        np.float32
                    )
                    for delta in update
                ]
            )

        # --------------------------------------------------------------
        # PLAIN AGGREGATION
        # --------------------------------------------------------------

        plain_aggregated_update = (
            plain_sum(
                weighted_updates
            )
        )

        # --------------------------------------------------------------
        # SECURE AGGREGATION
        # --------------------------------------------------------------

        secure_aggregated_update = (
            secure_sum(
                weighted_updates,
                num_clients=args.clients,
                seed=(
                    args.secure_seed
                    + round_number
                ),
            )
        )

        # --------------------------------------------------------------
        # SECURE AGGREGATION CORRECTNESS CHECK
        # --------------------------------------------------------------

        secure_relative_error = (
            relative_error(
                secure_aggregated_update,
                plain_aggregated_update,
            )
        )

        if secure_relative_error > 1e-4:

            raise RuntimeError(
                "Secure aggregation verification failed: "
                f"relative error="
                f"{secure_relative_error:.6e}"
            )

        # --------------------------------------------------------------
        # RECONSTRUCT GLOBAL MODEL
        # --------------------------------------------------------------

        new_global_weights = [
            (
                np.asarray(
                    global_weight,
                    dtype=np.float32,
                )
                + np.asarray(
                    aggregated_update,
                    dtype=np.float32,
                )
            ).astype(
                np.float32
            )
            for global_weight,
            aggregated_update in zip(
                global_weights,
                secure_aggregated_update,
            )
        ]

        # --------------------------------------------------------------
        # GLOBAL TEST EVALUATION
        # --------------------------------------------------------------

        metrics = evaluate_weights(
            new_global_weights,
            x_test,
            y_test,
            args.learning_rate,
        )

        round_seconds = (
            time.perf_counter()
            - round_start
        )

        row = {
            "round": round_number,
            "mae": float(
                metrics["mae"]
            ),
            "rmse": float(
                metrics["rmse"]
            ),
            "r2": float(
                metrics["r2"]
            ),
            "num_clients": args.clients,
            "total_examples": int(
                total_examples
            ),
            "mean_client_train_loss": float(
                np.mean(train_losses)
            ),
            "mean_client_train_mae": float(
                np.mean(train_maes)
            ),
            "mean_client_train_rmse": float(
                np.mean(train_rmses)
            ),
            "secure_aggregation": True,
            "secure_relative_error": float(
                secure_relative_error
            ),
            "dp_enabled": bool(
                args.dp
            ),
            "dp_noise_multiplier": (
                float(
                    args.dp_noise_multiplier
                )
                if args.dp
                else 0.0
            ),
            "round_seconds": float(
                round_seconds
            ),
        }

        all_round_metrics.append(
            row
        )

        print()

        print(
            "[SECURE AGGREGATION] "
            f"relative error="
            f"{secure_relative_error:.6e}"
        )

        print(
            f"[GLOBAL TEST] "
            f"Round {round_number}: "
            f"MAE={metrics['mae']:.6f} "
            f"RMSE={metrics['rmse']:.6f} "
            f"R2={metrics['r2']:.6f}"
        )

        print(
            f"[ROUND TIME] "
            f"{round_seconds:.2f} seconds"
        )

        global_weights = (
            new_global_weights
        )

        del client_weights
        del weighted_updates
        del plain_aggregated_update
        del secure_aggregated_update

        gc.collect()

    # ==================================================================
    # SAVE FINAL MODEL
    # ==================================================================

    total_seconds = (
        time.perf_counter()
        - experiment_start
    )

    final_model = build_model(
        learning_rate=args.learning_rate,
    )

    final_model.set_weights(
        global_weights
    )

    final_model.save(
        model_path
    )

    # ==================================================================
    # FINAL EVALUATION
    # ==================================================================

    final_metrics = evaluate_weights(
        global_weights,
        x_test,
        y_test,
        args.learning_rate,
    )

    # ==================================================================
    # SAVE ROUND METRICS
    # ==================================================================

    pd.DataFrame(
        all_round_metrics
    ).to_csv(
        round_metrics_path,
        index=False,
    )

    # ==================================================================
    # SAVE METADATA
    # ==================================================================

    output = {
        "experiment": (
            "standalone_secure_federated_acc"
        ),
        "experiment_name": (
            experiment_name
        ),
        "project_root": (
            str(PROJECT_ROOT)
        ),
        "num_clients": (
            args.clients
        ),
        "num_rounds": (
            args.rounds
        ),
        "local_epochs": (
            args.local_epochs
        ),
        "batch_size": (
            args.batch_size
        ),
        "learning_rate": (
            args.learning_rate
        ),
        "secure_aggregation": True,
        "secure_aggregation_method": (
            "pairwise_additive_masking"
        ),
        "secure_aggregation_seed": (
            args.secure_seed
        ),
        "requires_full_participation": True,
        "dropout_recovery": False,
        "malicious_client_protection": False,
        "cryptographic_key_exchange": False,
        "formal_security_proof": False,
        "dp_enabled": (
            bool(args.dp)
        ),
        "dp_clipping_norm": (
            float(
                args.dp_clipping_norm
            )
            if args.dp
            else None
        ),
        "dp_noise_multiplier": (
            float(
                args.dp_noise_multiplier
            )
            if args.dp
            else 0.0
        ),
        "dp_seed": (
            args.dp_seed
            if args.dp
            else None
        ),
        "test_samples": (
            int(len(y_test))
        ),
        "initial_mae": (
            float(
                initial_metrics["mae"]
            )
        ),
        "initial_rmse": (
            float(
                initial_metrics["rmse"]
            )
        ),
        "initial_r2": (
            float(
                initial_metrics["r2"]
            )
        ),
        "mae": (
            float(
                final_metrics["mae"]
            )
        ),
        "rmse": (
            float(
                final_metrics["rmse"]
            )
        ),
        "r2": (
            float(
                final_metrics["r2"]
            )
        ),
        "total_seconds": (
            float(total_seconds)
        ),
        "model_path": (
            str(model_path)
        ),
        "round_metrics_path": (
            str(round_metrics_path)
        ),
    }

    with open(
        final_metrics_path,
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            output,
            handle,
            indent=2,
        )

    # ==================================================================
    # FINAL CONSOLE OUTPUT
    # ==================================================================

    print()

    print(
        "=" * 78
    )

    print(
        "STANDALONE SECURE FEDERATED TRAINING COMPLETE"
    )

    print(
        "=" * 78
    )

    print(
        f"Final MAE : "
        f"{final_metrics['mae']:.6f}"
    )

    print(
        f"Final RMSE: "
        f"{final_metrics['rmse']:.6f}"
    )

    print(
        f"Final R2  : "
        f"{final_metrics['r2']:.6f}"
    )

    print(
        f"Model     : "
        f"{model_path}"
    )

    print(
        f"CSV       : "
        f"{round_metrics_path}"
    )

    print(
        f"JSON      : "
        f"{final_metrics_path}"
    )

    print(
        f"Total time: "
        f"{total_seconds:.2f} seconds"
    )

    print(
        "=" * 78
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

def main() -> None:

    args = parse_args()

    run_experiment(
        args
    )


if __name__ == "__main__":
    main()
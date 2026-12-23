from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PYTHON = sys.executable

SECURE_SERVER = (
    PROJECT_ROOT
    / "src"
    / "federated"
    / "secure_server_app.py"
)

RESULTS_ROOT = (
    PROJECT_ROOT
    / "results"
    / "secure_federated"
)


def run_experiment(
    name: str,
    rounds: int,
    clients: int = 10,
) -> None:

    result_dir = RESULTS_ROOT / name

    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        result_dir
        / "secure_federated_global_acc_dnn.keras"
    )

    env = os.environ.copy()

    env["ACC_PROJECT_ROOT"] = str(
        PROJECT_ROOT
    )

    env["ACC_RESULTS_DIR"] = str(
        result_dir
    )

    env["ACC_MODEL_PATH"] = str(
        model_path
    )

    print()
    print("=" * 76)
    print("SECURE FEDERATED EXPERIMENT")
    print("=" * 76)
    print(f"Experiment : {name}")
    print(f"Clients    : {clients}")
    print(f"Rounds     : {rounds}")
    print(f"Results    : {result_dir}")
    print("=" * 76)
    print()

    command = [
        "flwr",
        "run",
        ".",
        "local-simulation",
        "--stream",
    ]

    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        check=False,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            f"Experiment '{name}' failed "
            f"with exit code "
            f"{completed.returncode}."
        )

    metrics_file = (
        result_dir
        / "final_metrics.json"
    )

    model_file = (
        result_dir
        / "secure_federated_global_acc_dnn.keras"
    )

    if not metrics_file.exists():
        raise RuntimeError(
            "Experiment finished but "
            f"metrics file was not found:\n"
            f"{metrics_file}"
        )

    if not model_file.exists():
        raise RuntimeError(
            "Experiment finished but "
            f"model file was not found:\n"
            f"{model_file}"
        )

    print()
    print("=" * 76)
    print("EXPERIMENT VERIFIED")
    print("=" * 76)
    print(f"Metrics : {metrics_file}")
    print(f"Model   : {model_file}")
    print("=" * 76)


def main() -> None:

    RESULTS_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------------
    # Experiment 1
    # ---------------------------------------------------------------

    run_experiment(
        name="secure_10client_1round",
        rounds=1,
        clients=10,
    )

    # ---------------------------------------------------------------
    # Experiment 2
    # ---------------------------------------------------------------

    run_experiment(
        name="secure_10client_5round",
        rounds=5,
        clients=10,
    )

    print()
    print("=" * 76)
    print("ALL SECURE FEDERATED EXPERIMENTS COMPLETED")
    print("=" * 76)


if __name__ == "__main__":
    main()
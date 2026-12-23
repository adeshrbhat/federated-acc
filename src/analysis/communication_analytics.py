from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEDERATED_RESULTS = PROJECT_ROOT / "results" / "federated"
OUTPUT_DIR = PROJECT_ROOT / "results" / "communication"

ROUND_METRICS_PATH = FEDERATED_RESULTS / "round_metrics.csv"
FINAL_METRICS_PATH = FEDERATED_RESULTS / "final_metrics.json"
MODEL_PATH = PROJECT_ROOT / "models" / "federated_global_acc_dnn.keras"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not ROUND_METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Federated round metrics not found: {ROUND_METRICS_PATH}"
        )

    if not FINAL_METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Federated final metrics not found: {FINAL_METRICS_PATH}"
        )

    with open(FINAL_METRICS_PATH, "r", encoding="utf-8") as file:
        final_metrics = json.load(file)

    round_df = pd.read_csv(ROUND_METRICS_PATH)

    num_clients = int(final_metrics["num_clients"])
    num_rounds = int(final_metrics["num_rounds"])

    if num_clients <= 0:
        raise ValueError("Number of clients must be positive.")

    if num_rounds <= 0:
        raise ValueError("Number of rounds must be positive.")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Federated model not found: {MODEL_PATH}")

    saved_model_bytes = MODEL_PATH.stat().st_size

    # Previously measured TensorFlow model-weight payload.
    # Flower communicates model arrays, not the .keras storage file.
    model_weight_bytes = 45572
    model_weight_mb = model_weight_bytes / (1024 ** 2)

    rows = []

    for _, row in round_df.iterrows():
        round_number = int(row["round"])

        # Round 0 is initial global-model evaluation.
        if round_number == 0:
            continue

        participating_clients = num_clients

        # Server -> participating clients
        download_bytes = participating_clients * model_weight_bytes

        # Participating clients -> server
        upload_bytes = participating_clients * model_weight_bytes

        total_bytes = download_bytes + upload_bytes

        rows.append(
            {
                "round": round_number,
                "participating_clients": participating_clients,
                "model_weight_bytes": model_weight_bytes,
                "model_weight_mb": model_weight_mb,
                "download_bytes": download_bytes,
                "download_mb": download_bytes / (1024 ** 2),
                "upload_bytes": upload_bytes,
                "upload_mb": upload_bytes / (1024 ** 2),
                "total_communication_bytes": total_bytes,
                "total_communication_mb": total_bytes / (1024 ** 2),
                "mae": float(row["mae"]),
                "rmse": float(row["rmse"]),
                "r2": float(row["r2"]),
            }
        )

    communication_df = pd.DataFrame(rows)

    communication_csv = OUTPUT_DIR / "round_communication.csv"
    communication_df.to_csv(communication_csv, index=False)

    total_download_bytes = int(communication_df["download_bytes"].sum())
    total_upload_bytes = int(communication_df["upload_bytes"].sum())
    total_communication_bytes = int(
        communication_df["total_communication_bytes"].sum()
    )

    summary = {
        "experiment": final_metrics["experiment"],
        "num_clients": num_clients,
        "num_rounds": num_rounds,
        "communication_rounds_measured": len(communication_df),
        "model_parameters": 11393,
        "model_weight_bytes": model_weight_bytes,
        "model_weight_mb": model_weight_mb,
        "saved_keras_file_bytes": saved_model_bytes,
        "saved_keras_file_mb": saved_model_bytes / (1024 ** 2),
        "communication_model": (
            "Estimated federated model-payload communication. "
            "Each participating client downloads one global model "
            "and uploads one local model update per training round."
        ),
        "total_download_bytes": total_download_bytes,
        "total_download_mb": total_download_bytes / (1024 ** 2),
        "total_upload_bytes": total_upload_bytes,
        "total_upload_mb": total_upload_bytes / (1024 ** 2),
        "total_communication_bytes": total_communication_bytes,
        "total_communication_mb": total_communication_bytes / (1024 ** 2),
        "final_mae": float(final_metrics["final"]["mae"]),
        "final_rmse": float(final_metrics["final"]["rmse"]),
        "final_r2": float(final_metrics["final"]["r2"]),
        "note": (
            "These values estimate model-payload communication and do not "
            "represent measured Ethernet/TCP packet traffic, TLS overhead, "
            "serialization overhead, or physical network latency."
        ),
    }

    summary_path = OUTPUT_DIR / "communication_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    plt.figure(figsize=(10, 6))
    plt.plot(
        communication_df["round"],
        communication_df["total_communication_mb"],
        marker="o",
    )
    plt.xlabel("Federated Round")
    plt.ylabel("Estimated Communication (MB)")
    plt.title("Federated Model-Payload Communication per Round")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = OUTPUT_DIR / "communication_overview.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print("=" * 72)
    print("COMMUNICATION ANALYTICS COMPLETED")
    print("=" * 72)
    print(f"Clients: {num_clients}")
    print(f"Rounds: {num_rounds}")
    print("Model parameters: 11,393")
    print(f"Model weight payload: {model_weight_bytes:,} bytes")
    print(f"Model weight payload: {model_weight_mb:.6f} MB")
    print(
        f"Total estimated communication: "
        f"{total_communication_bytes:,} bytes"
    )
    print(
        f"Total estimated communication: "
        f"{total_communication_bytes / (1024 ** 2):.6f} MB"
    )
    print()
    print(f"CSV: {communication_csv}")
    print(f"JSON: {summary_path}")
    print(f"Plot: {plot_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()

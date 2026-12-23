from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.security.secure_aggregation import (
    SecureAggregation,
    SecureAggregationConfig,
    arrays_close,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "security"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def make_model_update(seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)

    return [
        rng.normal(0, 0.1, (128, 7)).astype(np.float32),
        rng.normal(0, 0.1, (128,)).astype(np.float32),
        rng.normal(0, 0.1, (64, 128)).astype(np.float32),
        rng.normal(0, 0.1, (64,)).astype(np.float32),
        rng.normal(0, 0.1, (32, 64)).astype(np.float32),
        rng.normal(0, 0.1, (32,)).astype(np.float32),
        rng.normal(0, 0.1, (32,)).astype(np.float32),
        rng.normal(0, 0.1, (1, 32)).astype(np.float32),
        rng.normal(0, 0.1, (1,)).astype(np.float32),
    ]


def plain_sum(updates):
    return [
        np.sum(
            [update[i] for update in updates],
            axis=0,
        ).astype(np.float32)
        for i in range(len(updates[0]))
    ]


def relative_error(a, b) -> float:
    numerator = np.sqrt(
        sum(
            np.sum((x.astype(np.float64) - y.astype(np.float64)) ** 2)
            for x, y in zip(a, b)
        )
    )

    denominator = np.sqrt(
        sum(
            np.sum(x.astype(np.float64) ** 2)
            for x in b
        )
    )

    if denominator == 0:
        return float(numerator)

    return float(numerator / denominator)


def run_experiment(num_clients: int) -> dict:
    print()
    print("=" * 72)
    print(f"SECURE AGGREGATION EXPERIMENT - {num_clients} CLIENTS")
    print("=" * 72)

    updates = [
        make_model_update(seed=1000 + client_id)
        for client_id in range(num_clients)
    ]

    secure = SecureAggregation(
        SecureAggregationConfig(
            num_clients=num_clients,
            seed=42,
        )
    )

    plain = plain_sum(updates)
    secure_result = secure.secure_aggregate(updates)

    error = relative_error(
        secure_result,
        plain,
    )

    passed = arrays_close(
        secure_result,
        plain,
        atol=1e-5,
    )

    masked_examples = [
        secure.mask_update(
            client_id,
            updates[client_id],
        )
        for client_id in range(num_clients)
    ]

    masking_changed_update = any(
        not arrays_close(
            updates[i],
            masked_examples[i],
            atol=1e-5,
        )
        for i in range(num_clients)
    )

    result = {
        "num_clients": num_clients,
        "seed": 42,
        "plain_aggregation": "sum",
        "secure_aggregation": "pairwise_additive_masking",
        "masking_changed_client_updates": masking_changed_update,
        "secure_equals_plain": passed,
        "relative_error": error,
        "status": "PASS" if passed and masking_changed_update else "FAIL",
    }

    print(f"Clients:              {num_clients}")
    print(f"Masking changed data: {masking_changed_update}")
    print(f"Relative error:       {error:.12e}")
    print(f"Secure == plain:      {passed}")
    print(f"RESULT:               {result['status']}")

    return result


def main():
    results = [
        run_experiment(2),
        run_experiment(10),
    ]

    output = {
        "experiment": "Secure Aggregation Numerical Validation",
        "protocol": "Pairwise Additive Masking",
        "results": results,
        "overall_status": (
            "PASS"
            if all(r["status"] == "PASS" for r in results)
            else "FAIL"
        ),
    }

    output_path = RESULTS_DIR / "secure_aggregation_experiment.json"

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            indent=2,
        )

    print()
    print("=" * 72)
    print(f"Overall result: {output['overall_status']}")
    print(f"Saved to: {output_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()

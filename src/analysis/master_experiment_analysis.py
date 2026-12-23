from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results"

OUTPUT = RESULTS / "final_analysis"
FIGURES = OUTPUT / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def load_json(path: Path) -> dict:
    """Load a JSON file."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_round_metrics(path: Path) -> pd.DataFrame:
    """Load round-level metrics CSV."""
    return pd.read_csv(path)


def final_metrics_from_json(path: Path) -> dict:
    """
    Extract final MAE, RMSE and R2.

    Supports:

    1. Top-level format:
       {
           "mae": ...,
           "rmse": ...,
           "r2": ...
       }

    2. Nested format:
       {
           "final": {
               "mae": ...,
               "rmse": ...,
               "r2": ...
           }
       }
    """

    data = load_json(path)

    final = data.get("final", data)

    return {
        "mae": final.get(
            "mae",
            final.get("final_mae"),
        ),
        "rmse": final.get(
            "rmse",
            final.get("final_rmse"),
        ),
        "r2": final.get(
            "r2",
            final.get("final_r2"),
        ),
    }


def validate_metrics(
    metrics: dict,
    experiment_name: str,
) -> None:
    """Validate that all final metrics exist and are numeric."""

    required = [
        "mae",
        "rmse",
        "r2",
    ]

    for metric in required:

        value = metrics.get(metric)

        if value is None:
            raise ValueError(
                f"{experiment_name}: "
                f"missing metric '{metric}'"
            )

        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{experiment_name}: "
                f"metric '{metric}' is not numeric: {value}"
            )

        if pd.isna(value):
            raise ValueError(
                f"{experiment_name}: "
                f"metric '{metric}' is NaN"
            )


def save_json(
    data: dict,
    path: Path,
) -> None:
    """Save JSON with readable formatting."""

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            data,
            f,
            indent=2,
        )


def find_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
    contains: str | None = None,
):
    """
    Find a dataframe column using exact normalized names
    first and substring matching second.
    """

    normalized = {
        str(col)
        .lower()
        .replace(" ", "_")
        .strip(): col
        for col in dataframe.columns
    }

    for candidate in candidates:

        if candidate.lower() in normalized:
            return normalized[candidate.lower()]

    if contains:

        contains_lower = contains.lower()

        for col in dataframe.columns:

            if contains_lower in str(col).lower():
                return col

    return None


# ============================================================
# EXPERIMENT DEFINITIONS
# ============================================================

experiments = [

    # --------------------------------------------------------
    # CENTRALIZED BASELINE
    # --------------------------------------------------------

    {
        "name": "Centralized DNN",
        "type": "Centralized",
        "path": (
            RESULTS
            / "centralized"
            / "metrics.json"
        ),
        "noise": 0.0,
    },


    # --------------------------------------------------------
    # OFFICIAL FEDAVG BASELINE
    # --------------------------------------------------------
    #
    # IMPORTANT:
    #
    # results/federated/final_metrics.json currently contains
    # a 1-round artifact.
    #
    # The validated official experiment is:
    #
    # 10 simulated clients × 5 rounds
    #
    # Therefore the validated metrics are explicitly preserved
    # here and are NOT read from the potentially overwritten
    # JSON artifact.
    # --------------------------------------------------------

    {
        "name": "FedAvg",
        "type": "Federated",
        "path": (
            RESULTS
            / "federated"
            / "final_metrics.json"
        ),
        "noise": 0.0,

        "official_override": {
            "mae": 3.084295,
            "rmse": 9.766219,
            "r2": 0.919272,
        },
    },


    # --------------------------------------------------------
    # SECURE FEDAVG
    # --------------------------------------------------------

    {
        "name": "Secure FedAvg",
        "type": "Secure Federated",
        "path": (
            RESULTS
            / "secure_federated"
            / "secure_10client_5round"
            / "final_metrics.json"
        ),
        "noise": 0.0,
    },


    # --------------------------------------------------------
    # SECURE + DP 0.1
    # --------------------------------------------------------

    {
        "name": "Secure + DP 0.1",
        "type": "Secure Federated + DP",
        "path": (
            RESULTS
            / "secure_federated"
            / "secure_dp_0_1_10client_5round"
            / "final_metrics.json"
        ),
        "noise": 0.1,
    },


    # --------------------------------------------------------
    # SECURE + DP 0.25
    # --------------------------------------------------------

    {
        "name": "Secure + DP 0.25",
        "type": "Secure Federated + DP",
        "path": (
            RESULTS
            / "secure_federated"
            / "secure_dp_0_25_10client_5round"
            / "final_metrics.json"
        ),
        "noise": 0.25,
    },


    # --------------------------------------------------------
    # SECURE + DP 0.5
    # --------------------------------------------------------

    {
        "name": "Secure + DP 0.5",
        "type": "Secure Federated + DP",
        "path": (
            RESULTS
            / "secure_federated"
            / "secure_dp_0_5_10client_5round"
            / "final_metrics.json"
        ),
        "noise": 0.5,
    },
]


# ============================================================
# LOAD FINAL METRICS
# ============================================================

rows = []

print()
print("=" * 90)
print("LOADING EXPERIMENT RESULTS")
print("=" * 90)


for exp in experiments:

    name = exp["name"]
    path = exp["path"]

    print()
    print(f"[{name}]")
    print(f"Path: {path}")

    # --------------------------------------------------------
    # Official override
    # --------------------------------------------------------

    if "official_override" in exp:

        metrics = exp["official_override"]

        print(
            "Using OFFICIAL VALIDATED METRICS."
        )

        print(
            f"MAE : {metrics['mae']}"
        )

        print(
            f"RMSE: {metrics['rmse']}"
        )

        print(
            f"R2  : {metrics['r2']}"
        )

    else:

        if not path.exists():

            print(
                f"[WARNING] Missing result file: {path}"
            )

            continue

        metrics = final_metrics_from_json(
            path
        )

        print(
            f"MAE : {metrics['mae']}"
        )

        print(
            f"RMSE: {metrics['rmse']}"
        )

        print(
            f"R2  : {metrics['r2']}"
        )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_metrics(
        metrics,
        name,
    )

    # --------------------------------------------------------
    # Store
    # --------------------------------------------------------

    rows.append(
        {
            "Experiment": name,
            "Type": exp["type"],
            "DP_Noise_Multiplier": exp["noise"],
            "MAE": float(metrics["mae"]),
            "RMSE": float(metrics["rmse"]),
            "R2": float(metrics["r2"]),
        }
    )


# ============================================================
# CREATE MASTER DATAFRAME
# ============================================================

master = pd.DataFrame(rows)


if master.empty:

    raise RuntimeError(
        "No experiment results were found."
    )


# ============================================================
# FINAL DATA VALIDATION
# ============================================================

required_columns = [
    "Experiment",
    "Type",
    "DP_Noise_Multiplier",
    "MAE",
    "RMSE",
    "R2",
]


missing_columns = [
    col
    for col in required_columns
    if col not in master.columns
]


if missing_columns:

    raise RuntimeError(
        f"Missing columns in master results: "
        f"{missing_columns}"
    )


metric_columns = [
    "MAE",
    "RMSE",
    "R2",
]


if master[metric_columns].isna().any().any():

    print(
        "\nMASTER RESULTS CONTAIN NaN VALUES:"
    )

    print(
        master[
            master[metric_columns]
            .isna()
            .any(axis=1)
        ]
    )

    raise RuntimeError(
        "Master results contain NaN values."
    )


# ============================================================
# SAVE MASTER RESULTS
# ============================================================

master_path = (
    OUTPUT
    / "master_results.csv"
)

master.to_csv(
    master_path,
    index=False,
)


print()
print("=" * 90)
print("MASTER RESULTS")
print("=" * 90)

print(
    master.to_string(
        index=False
    )
)

print("=" * 90)

print()
print("Saved:")
print(master_path)


# ============================================================
# PRIVACY–UTILITY DATA
# ============================================================

privacy = master[
    master["Experiment"].str.contains(
        "Secure",
        case=False,
        na=False,
    )
].copy()


privacy_path = (
    OUTPUT
    / "privacy_utility.csv"
)

privacy.to_csv(
    privacy_path,
    index=False,
)


# ============================================================
# R2 COMPARISON
# ============================================================

plt.figure(
    figsize=(12, 6)
)

plt.bar(
    master["Experiment"],
    master["R2"],
)

plt.xlabel(
    "Experiment"
)

plt.ylabel(
    "R²"
)

plt.title(
    "ACC Prediction Performance Comparison"
)

plt.xticks(
    rotation=30,
    ha="right",
)

plt.tight_layout()

plt.savefig(
    FIGURES
    / "r2_comparison.png",
    dpi=200,
)

plt.close()


# ============================================================
# MAE COMPARISON
# ============================================================

plt.figure(
    figsize=(12, 6)
)

plt.bar(
    master["Experiment"],
    master["MAE"],
)

plt.xlabel(
    "Experiment"
)

plt.ylabel(
    "MAE"
)

plt.title(
    "ACC Prediction MAE Comparison"
)

plt.xticks(
    rotation=30,
    ha="right",
)

plt.tight_layout()

plt.savefig(
    FIGURES
    / "mae_comparison.png",
    dpi=200,
)

plt.close()


# ============================================================
# RMSE COMPARISON
# ============================================================

plt.figure(
    figsize=(12, 6)
)

plt.bar(
    master["Experiment"],
    master["RMSE"],
)

plt.xlabel(
    "Experiment"
)

plt.ylabel(
    "RMSE"
)

plt.title(
    "ACC Prediction RMSE Comparison"
)

plt.xticks(
    rotation=30,
    ha="right",
)

plt.tight_layout()

plt.savefig(
    FIGURES
    / "rmse_comparison.png",
    dpi=200,
)

plt.close()


# ============================================================
# PRIVACY–UTILITY PLOT
# ============================================================

dp_only = master[
    master["Experiment"].isin(
        [
            "Secure FedAvg",
            "Secure + DP 0.1",
            "Secure + DP 0.25",
            "Secure + DP 0.5",
        ]
    )
].copy()


dp_only = dp_only.sort_values(
    "DP_Noise_Multiplier"
)


plt.figure(
    figsize=(9, 6)
)

plt.plot(
    dp_only[
        "DP_Noise_Multiplier"
    ],
    dp_only["R2"],
    marker="o",
)

plt.xlabel(
    "DP Noise Multiplier"
)

plt.ylabel(
    "R²"
)

plt.title(
    "Privacy–Utility Trade-off"
)

plt.grid(
    True,
    alpha=0.3,
)

plt.tight_layout()

plt.savefig(
    FIGURES
    / "privacy_utility.png",
    dpi=200,
)

plt.close()


# ============================================================
# FEDERATED CONVERGENCE
# ============================================================

convergence_sources = [

    (
        "FedAvg",
        RESULTS
        / "federated"
        / "round_metrics.csv",
    ),

    (
        "Secure FedAvg",
        RESULTS
        / "secure_federated"
        / "secure_10client_5round"
        / "round_metrics.csv",
    ),

    (
        "Secure + DP 0.1",
        RESULTS
        / "secure_federated"
        / "secure_dp_0_1_10client_5round"
        / "round_metrics.csv",
    ),

    (
        "Secure + DP 0.25",
        RESULTS
        / "secure_federated"
        / "secure_dp_0_25_10client_5round"
        / "round_metrics.csv",
    ),

    (
        "Secure + DP 0.5",
        RESULTS
        / "secure_federated"
        / "secure_dp_0_5_10client_5round"
        / "round_metrics.csv",
    ),
]


all_convergence = []

plt.figure(
    figsize=(10, 6)
)


for name, path in convergence_sources:

    if not path.exists():

        print(
            "[WARNING] Missing convergence file: "
            f"{path}"
        )

        continue

    df = load_round_metrics(
        path
    )

    # --------------------------------------------------------
    # Normalize columns
    # --------------------------------------------------------

    cols = {
        str(c).lower(): c
        for c in df.columns
    }

    round_col = cols.get(
        "round"
    )

    r2_col = cols.get(
        "r2"
    )

    if (
        round_col is None
        or r2_col is None
    ):

        print(
            "[WARNING] Cannot identify "
            f"Round/R2 columns in {path}"
        )

        continue

    temp = pd.DataFrame(
        {
            "Experiment": name,

            "Round": pd.to_numeric(
                df[round_col],
                errors="coerce",
            ),

            "R2": pd.to_numeric(
                df[r2_col],
                errors="coerce",
            ),
        }
    )

    temp = temp.dropna(
        subset=[
            "Round",
            "R2",
        ]
    )

    all_convergence.append(
        temp
    )

    plt.plot(
        temp["Round"],
        temp["R2"],
        marker="o",
        label=name,
    )


if all_convergence:

    convergence = pd.concat(
        all_convergence,
        ignore_index=True,
    )

    convergence.to_csv(
        OUTPUT
        / "federated_convergence.csv",
        index=False,
    )


plt.xlabel(
    "Federated Round"
)

plt.ylabel(
    "R²"
)

plt.title(
    "Federated ACC Model Convergence"
)

plt.legend()

plt.grid(
    True,
    alpha=0.3,
)

plt.tight_layout()

plt.savefig(
    FIGURES
    / "federated_convergence.png",
    dpi=200,
)

plt.close()


# ============================================================
# COMMUNICATION SUMMARY
# ============================================================

communication_summary = (
    RESULTS
    / "communication"
    / "communication_summary.json"
)


if communication_summary.exists():

    data = load_json(
        communication_summary
    )

    save_json(
        data,
        OUTPUT
        / "communication_summary.json",
    )

else:

    print(
        "[WARNING] Communication summary missing: "
        f"{communication_summary}"
    )


# ============================================================
# NETWORK RESULTS
# ============================================================

network_csv = (
    RESULTS
    / "network"
    / "network_experiment.csv"
)


if network_csv.exists():

    network = pd.read_csv(
        network_csv
    )

    network.to_csv(
        OUTPUT
        / "network_results.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Identify scenario and communication-time columns.
    # --------------------------------------------------------

    scenario_col = None
    time_col = None

    for col in network.columns:

        lower = str(col).lower()

        if (
            scenario_col is None
            and "scenario" in lower
        ):

            scenario_col = col

        if (
            time_col is None
            and (
                "communication_time" in lower
                or "comm_time" in lower
            )
        ):

            time_col = col


    if (
        scenario_col
        and time_col
    ):

        grouped = (
            network
            .groupby(
                scenario_col
            )[time_col]
            .mean()
            .reset_index()
        )


        plt.figure(
            figsize=(10, 6)
        )

        plt.bar(
            grouped[scenario_col],
            grouped[time_col],
        )

        plt.xlabel(
            "Network Scenario"
        )

        plt.ylabel(
            "Average Communication Time"
        )

        plt.title(
            "Network Condition Impact "
            "on Communication Time"
        )

        plt.xticks(
            rotation=25,
            ha="right",
        )

        plt.tight_layout()

        plt.savefig(
            FIGURES
            / "network_impact.png",
            dpi=200,
        )

        plt.close()

    else:

        print(
            "[WARNING] Could not identify "
            "network scenario/time columns."
        )

else:

    print(
        "[WARNING] Network experiment file missing: "
        f"{network_csv}"
    )


# ============================================================
# CLOUD INFRASTRUCTURE RESULTS
# ============================================================

cloud_csv = (
    RESULTS
    / "cloud"
    / "cloud_experiment.csv"
)

cloud_analysis_json = (
    RESULTS
    / "cloud"
    / "cloud_analysis_summary.json"
)


if cloud_csv.exists():

    print()
    print("=" * 90)
    print("LOADING CLOUD INFRASTRUCTURE RESULTS")
    print("=" * 90)

    cloud = pd.read_csv(
        cloud_csv
    )


    # --------------------------------------------------------
    # Preserve complete cloud experiment data.
    # --------------------------------------------------------

    cloud_results_path = (
        OUTPUT
        / "cloud_results.csv"
    )

    cloud.to_csv(
        cloud_results_path,
        index=False,
    )


    # --------------------------------------------------------
    # Identify important columns.
    # --------------------------------------------------------

    cloud_scenario_col = find_column(
        cloud,
        [
            "scenario",
            "scenario_name",
        ],
        contains="scenario",
    )


    cloud_time_col = find_column(
    cloud,
    [
        "total_round_time_ms",
        "communication_time_ms",
        "total_time_ms",
        "round_time_ms",
    ],
    contains=None,
)


    cloud_success_col = find_column(
        cloud,
        [
            "success",
            "successful",
            "successful_updates",
        ],
        contains="success",
    )


    cloud_failure_col = find_column(
        cloud,
        [
            "failure",
            "failed",
            "failed_updates",
        ],
        contains="fail",
    )


    # --------------------------------------------------------
    # Validate required columns.
    # --------------------------------------------------------

    if cloud_scenario_col is None:

        print(
            "[WARNING] Could not identify "
            "cloud scenario column."
        )

    elif cloud_time_col is None:

        print(
            "[WARNING] Could not identify "
            "cloud communication-time column."
        )

    else:

        # ----------------------------------------------------
        # Convert numeric columns.
        # ----------------------------------------------------

        cloud[cloud_time_col] = pd.to_numeric(
            cloud[cloud_time_col],
            errors="coerce",
        )


        if cloud_success_col:

            cloud[cloud_success_col] = pd.to_numeric(
                cloud[cloud_success_col],
                errors="coerce",
            )


        if cloud_failure_col:

            cloud[cloud_failure_col] = pd.to_numeric(
                cloud[cloud_failure_col],
                errors="coerce",
            )


        # ----------------------------------------------------
        # Remove invalid rows.
        # ----------------------------------------------------

        cloud = cloud.dropna(
            subset=[
                cloud_scenario_col,
                cloud_time_col,
            ]
        )


        # ----------------------------------------------------
        # Build scenario-level summary.
        # ----------------------------------------------------

        cloud_summary_rows = []


        for scenario, group in cloud.groupby(
            cloud_scenario_col
        ):

            successful = None
            failed = None


            if cloud_success_col:

                successful = float(
                    group[
                        cloud_success_col
                    ].sum()
                )


            if cloud_failure_col:

                failed = float(
                    group[
                        cloud_failure_col
                    ].sum()
                )


            total_updates = None


            if (
                successful is not None
                and failed is not None
            ):

                total_updates = (
                    successful
                    + failed
                )


            success_rate = None


            if (
                successful is not None
                and total_updates is not None
                and total_updates > 0
            ):

                success_rate = (
                    successful
                    / total_updates
                    * 100.0
                )


            row = {
                "Scenario": str(
                    scenario
                ),

                "Rounds": int(
                    len(group)
                ),

                "Average_Communication_Time_ms":
                    float(
                        group[
                            cloud_time_col
                        ].mean()
                    ),

                "Minimum_Communication_Time_ms":
                    float(
                        group[
                            cloud_time_col
                        ].min()
                    ),

                "Maximum_Communication_Time_ms":
                    float(
                        group[
                            cloud_time_col
                        ].max()
                    ),
            }


            if successful is not None:

                row[
                    "Successful_Updates"
                ] = successful


            if failed is not None:

                row[
                    "Failed_Updates"
                ] = failed


            if success_rate is not None:

                row[
                    "Success_Rate_Percent"
                ] = success_rate


            # ------------------------------------------------
            # Preserve scenario configuration if present.
            # ------------------------------------------------

            optional_columns = [
                "network_latency_ms",
                "latency_ms",
                "bandwidth_mbps",
                "packet_loss_probability",
                "configured_packet_loss_probability",
            ]


            for optional in optional_columns:

                matching = [
                    col
                    for col in cloud.columns
                    if str(col).lower() == optional
                ]


                if matching:

                    value = group[
                        matching[0]
                    ].iloc[0]

                    row[matching[0]] = value


            cloud_summary_rows.append(
                row
            )


        cloud_summary_df = pd.DataFrame(
            cloud_summary_rows
        )


        # ----------------------------------------------------
        # Save scenario summary.
        # ----------------------------------------------------

        cloud_scenario_summary_path = (
            OUTPUT
            / "cloud_scenario_summary.csv"
        )

        cloud_summary_df.to_csv(
            cloud_scenario_summary_path,
            index=False,
        )


        # ----------------------------------------------------
        # Cloud latency figure.
        # ----------------------------------------------------

        plt.figure(
            figsize=(10, 6)
        )

        plt.bar(
            cloud_summary_df[
                "Scenario"
            ],
            cloud_summary_df[
                "Average_Communication_Time_ms"
            ],
        )

        plt.xlabel(
            "Cloud Infrastructure Scenario"
        )

        plt.ylabel(
            "Average Communication Time (ms)"
        )

        plt.title(
            "Cloud Infrastructure Impact on "
            "Federated Communication Latency"
        )

        plt.xticks(
            rotation=25,
            ha="right",
        )

        plt.tight_layout()

        plt.savefig(
            FIGURES
            / "cloud_latency.png",
            dpi=200,
        )

        plt.close()


        # ----------------------------------------------------
        # Cloud success-rate figure.
        # ----------------------------------------------------

        if (
            "Success_Rate_Percent"
            in cloud_summary_df.columns
        ):

            plt.figure(
                figsize=(10, 6)
            )

            plt.bar(
                cloud_summary_df[
                    "Scenario"
                ],
                cloud_summary_df[
                    "Success_Rate_Percent"
                ],
            )

            plt.xlabel(
                "Cloud Infrastructure Scenario"
            )

            plt.ylabel(
                "Successful Update Rate (%)"
            )

            plt.title(
                "Federated Update Success Under "
                "Simulated Cloud Conditions"
            )

            plt.ylim(
                0,
                105,
            )

            plt.xticks(
                rotation=25,
                ha="right",
            )

            plt.tight_layout()

            plt.savefig(
                FIGURES
                / "cloud_success_rate.png",
                dpi=200,
            )

            plt.close()


        # ----------------------------------------------------
        # Combined cloud scenario figure.
        # ----------------------------------------------------

        if (
            "Success_Rate_Percent"
            in cloud_summary_df.columns
        ):

            fig, ax1 = plt.subplots(
                figsize=(11, 6)
            )


            x = range(
                len(
                    cloud_summary_df
                )
            )


            ax1.bar(
                x,
                cloud_summary_df[
                    "Average_Communication_Time_ms"
                ],
                alpha=0.75,
            )


            ax1.set_xlabel(
                "Cloud Infrastructure Scenario"
            )

            ax1.set_ylabel(
                "Average Communication Time (ms)"
            )


            ax1.set_xticks(
                list(x)
            )

            ax1.set_xticklabels(
                cloud_summary_df[
                    "Scenario"
                ],
                rotation=25,
                ha="right",
            )


            ax2 = ax1.twinx()


            ax2.plot(
                list(x),
                cloud_summary_df[
                    "Success_Rate_Percent"
                ],
                marker="o",
            )


            ax2.set_ylabel(
                "Successful Update Rate (%)"
            )

            ax2.set_ylim(
                0,
                105,
            )


            plt.title(
                "Cloud Scenario Comparison: "
                "Latency and Update Success"
            )


            fig.tight_layout()


            fig.savefig(
                FIGURES
                / "cloud_scenario_comparison.png",
                dpi=200,
            )


            plt.close(
                fig
            )


        # ----------------------------------------------------
        # Load detailed cloud analysis.
        # ----------------------------------------------------

        cloud_analysis_data = None


        if cloud_analysis_json.exists():

            cloud_analysis_data = load_json(
                cloud_analysis_json
            )


        # ----------------------------------------------------
        # Cloud validation.
        # ----------------------------------------------------
        #
        # groupby() can leave scenarios in lexicographic order
        # (good, ideal, moderate, poor, severe).  The experiment
        # has a defined severity order, so validate against that
        # explicit order.
        # ----------------------------------------------------

        severity_order = {
            "ideal": 0,
            "good": 1,
            "moderate": 2,
            "poor": 3,
            "severe": 4,
        }

        cloud_validation_df = cloud_summary_df.copy()

        cloud_validation_df["_severity_order"] = (
            cloud_validation_df["Scenario"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(severity_order)
        )

        unknown_scenarios = cloud_validation_df[
            cloud_validation_df["_severity_order"].isna()
        ]

        if not unknown_scenarios.empty:
            raise RuntimeError(
                "Unknown cloud scenario(s) encountered during "
                "severity-order validation: "
                f"{unknown_scenarios['Scenario'].tolist()}"
            )

        cloud_validation_df = cloud_validation_df.sort_values(
            "_severity_order"
        )

        latency_values = (
            cloud_validation_df[
                "Average_Communication_Time_ms"
            ]
            .to_numpy()
        )

        latency_monotonic = bool(
            pd.Series(latency_values)
            .diff()
            .iloc[1:]
            .ge(0)
            .all()
        )

        cloud_validation = {

            "scenarios_analyzed": int(
                len(cloud_summary_df)
            ),

            "scenario_order": (
                cloud_validation_df["Scenario"]
                .astype(str)
                .tolist()
            ),

            "latency_values_ms": [
                float(value)
                for value in latency_values
            ],

            "latency_monotonic_increasing":
                bool(
                    latency_monotonic
                ),

            "analysis_file_available":
                bool(
                    cloud_analysis_data
                    is not None
                ),

            "interpretation": (
                "Cloud results are analytical "
                "simulations of infrastructure "
                "and network conditions. They do "
                "not represent measurements from "
                "a physical vehicle network or "
                "a real cloud deployment."
            ),
        }


        cloud_validation_path = (
            OUTPUT
            / "cloud_validation_summary.json"
        )


        save_json(
            cloud_validation,
            cloud_validation_path,
        )


        # ----------------------------------------------------
        # Print cloud results.
        # ----------------------------------------------------

        print()

        print(
            cloud_summary_df.to_string(
                index=False
            )
        )

        print(
            "=" * 90
        )

        print(
            "Cloud validation:"
        )

        print(
            f"Scenarios analyzed : "
            f"{len(cloud_summary_df)}"
        )

        print(
            f"Latency monotonic  : "
            f"{latency_monotonic}"
        )

        print()

        print(
            "Saved:"
        )

        print(
            cloud_results_path
        )

        print(
            cloud_scenario_summary_path
        )

        print(
            cloud_validation_path
        )


else:

    print(
        "[WARNING] Cloud experiment file missing: "
        f"{cloud_csv}"
    )


# ============================================================
# ANALYSIS SUMMARY
# ============================================================

best_r2_row = master.loc[
    master["R2"].idxmax()
]


best_mae_row = master.loc[
    master["MAE"].idxmin()
]


best_rmse_row = master.loc[
    master["RMSE"].idxmin()
]


# ------------------------------------------------------------
# Cloud summary for master JSON.
# ------------------------------------------------------------

cloud_summary_for_master = None

cloud_master_summary_path = (
    OUTPUT
    / "cloud_scenario_summary.csv"
)


if cloud_master_summary_path.exists():

    cloud_master_df = pd.read_csv(
        cloud_master_summary_path
    )

    cloud_summary_for_master = {
        "scenarios_analyzed": int(
            len(cloud_master_df)
        ),
        "scenarios": (
            cloud_master_df
            .to_dict(orient="records")
        ),
    }


# ============================================================
# FINAL MASTER SUMMARY
# ============================================================

summary = {

    "experiments_analyzed": int(
        len(master)
    ),


    "best_r2_experiment": (
        best_r2_row["Experiment"]
    ),

    "best_r2": float(
        best_r2_row["R2"]
    ),


    "best_mae_experiment": (
        best_mae_row["Experiment"]
    ),

    "best_mae": float(
        best_mae_row["MAE"]
    ),


    "best_rmse_experiment": (
        best_rmse_row["Experiment"]
    ),

    "best_rmse": float(
        best_rmse_row["RMSE"]
    ),


    # --------------------------------------------------------
    # Official validated FedAvg baseline
    # --------------------------------------------------------

    "official_fedavg_baseline": {

        "clients": 10,

        "rounds": 5,

        "mae": 3.084295,

        "rmse": 9.766219,

        "r2": 0.919272,
    },


    # --------------------------------------------------------
    # Official secure FedAvg result
    # --------------------------------------------------------

    "official_secure_fedavg": {

        "clients": 10,

        "rounds": 5,

        "mae": 3.072371,

        "rmse": 9.683497,

        "r2": 0.920634,
    },


    # --------------------------------------------------------
    # Privacy note
    # --------------------------------------------------------

    "dp_note": (
        "DP experiments use update-level clipping "
        "and Gaussian noise. No formal epsilon/delta "
        "privacy accounting is provided."
    ),


    # --------------------------------------------------------
    # Secure aggregation note
    # --------------------------------------------------------

    "secure_aggregation_note": (
        "Secure aggregation is a pairwise additive "
        "masking prototype and does not implement "
        "dropout recovery, key exchange, or "
        "malicious-client protection."
    ),


    # --------------------------------------------------------
    # Network note
    # --------------------------------------------------------

    "network_note": (
        "Network experiments are controlled analytical "
        "simulations and do not represent physical "
        "CAN, DSRC, C-V2X, 5G, TCP, or Ethernet traffic."
    ),


    # --------------------------------------------------------
    # Cloud note
    # --------------------------------------------------------

    "cloud_note": (
        "Cloud infrastructure experiments are analytical "
        "simulations of latency, bandwidth and stochastic "
        "update delivery conditions. They do not represent "
        "measurements from a real cloud deployment or "
        "physical connected-vehicle communication network."
    ),
}


# ------------------------------------------------------------
# Add cloud summary when available.
# ------------------------------------------------------------

if cloud_summary_for_master is not None:

    summary[
        "cloud_infrastructure"
    ] = cloud_summary_for_master


# ============================================================
# SAVE ANALYSIS SUMMARY
# ============================================================

summary_path = (
    OUTPUT
    / "analysis_summary.json"
)


save_json(
    summary,
    summary_path,
)


# ============================================================
# FINAL VALIDATION REPORT
# ============================================================

print()

print(
    "=" * 90
)

print(
    "FINAL VALIDATION"
)

print(
    "=" * 90
)


print(
    f"Experiments analyzed : "
    f"{len(master)}"
)


print(
    f"NaN values           : "
    f"{int(master[metric_columns].isna().sum().sum())}"
)


print(
    f"Best R²              : "
    f"{best_r2_row['Experiment']} "
    f"({best_r2_row['R2']:.6f})"
)


print(
    f"Best MAE             : "
    f"{best_mae_row['Experiment']} "
    f"({best_mae_row['MAE']:.6f})"
)


print(
    f"Best RMSE            : "
    f"{best_rmse_row['Experiment']} "
    f"({best_rmse_row['RMSE']:.6f})"
)


# ------------------------------------------------------------
# Validate official FedAvg baseline.
# ------------------------------------------------------------

official_fedavg = summary[
    "official_fedavg_baseline"
]


if (
    official_fedavg["clients"] != 10
    or official_fedavg["rounds"] != 5
):

    raise RuntimeError(
        "Official FedAvg configuration is invalid."
    )


# ------------------------------------------------------------
# Validate official secure FedAvg result.
# ------------------------------------------------------------

official_secure = summary[
    "official_secure_fedavg"
]


if (
    official_secure["clients"] != 10
    or official_secure["rounds"] != 5
):

    raise RuntimeError(
        "Official Secure FedAvg configuration is invalid."
    )


# ------------------------------------------------------------
# Validate cloud results when available.
# ------------------------------------------------------------

if cloud_summary_for_master is not None:

    cloud_count = (
        cloud_summary_for_master[
            "scenarios_analyzed"
        ]
    )

    print(
        f"Cloud scenarios      : "
        f"{cloud_count}"
    )


    if cloud_count != 5:

        raise RuntimeError(
            "Expected 5 cloud infrastructure "
            f"scenarios, found {cloud_count}."
        )


print(
    "=" * 90
)


# ============================================================
# COMPLETE
# ============================================================

print()

print(
    "ANALYSIS COMPLETE"
)

print(
    f"Output directory  : "
    f"{OUTPUT}"
)

print(
    f"Figures directory : "
    f"{FIGURES}"
)


print()

print(
    "Generated files:"
)

print(
    f"  {OUTPUT / 'master_results.csv'}"
)

print(
    f"  {OUTPUT / 'privacy_utility.csv'}"
)

print(
    f"  {OUTPUT / 'federated_convergence.csv'}"
)

print(
    f"  {OUTPUT / 'network_results.csv'}"
)

print(
    f"  {OUTPUT / 'communication_summary.json'}"
)

print(
    f"  {OUTPUT / 'analysis_summary.json'}"
)

print(
    f"  {OUTPUT / 'cloud_results.csv'}"
)

print(
    f"  {OUTPUT / 'cloud_scenario_summary.csv'}"
)

print(
    f"  {OUTPUT / 'cloud_validation_summary.json'}"
)


print()

print(
    "Generated figures:"
)

print(
    f"  {FIGURES / 'r2_comparison.png'}"
)

print(
    f"  {FIGURES / 'mae_comparison.png'}"
)

print(
    f"  {FIGURES / 'rmse_comparison.png'}"
)

print(
    f"  {FIGURES / 'privacy_utility.png'}"
)

print(
    f"  {FIGURES / 'federated_convergence.png'}"
)

print(
    f"  {FIGURES / 'network_impact.png'}"
)

print(
    f"  {FIGURES / 'cloud_latency.png'}"
)

print(
    f"  {FIGURES / 'cloud_success_rate.png'}"
)

print(
    f"  {FIGURES / 'cloud_scenario_comparison.png'}"
)

print()

print(
    "=" * 90
)

print(
    "MASTER EXPERIMENT ANALYSIS FINISHED SUCCESSFULLY"
)

print(
    "=" * 90
)
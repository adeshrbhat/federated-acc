# Federated learning for adaptive cruise control

A research dashboard that predicts the gap to a lead vehicle one second ahead. Compare centralized training, federated averaging, pairwise masking and noisy model updates on I-24 driving observations.

[Project walkthrough](Review/Brainrot.pdf) · [Technical study guide](Review/ACC-Study-Guide.pdf) · [Quick reference](Review/ACC-Quick-Revision.pdf)

## Run locally

From the repository root in PowerShell with Python 3.13 installed, run the following commands.

    py -3.13 -m venv "$HOME/major-project-venv"
    & "$HOME/major-project-venv/Scripts/python.exe" -m pip install . -r dashboard/requirements-dashboard.txt cryptography matplotlib pytest
    & "$HOME/major-project-venv/Scripts/python.exe" -m streamlit run dashboard/app.py

On Windows, the included ACC Dashboard.exe uses that same environment. Its source is in scripts/DashboardLauncher.cs. The launcher starts a local server and opens a browser. Use the tray icon to stop it.

Start with **ACC scenario lab** to make a prediction from the saved model, then open **Model comparison** to inspect historical runs. The demo animation illustrates the protocol. The training view follows local process logs.

## Recorded results

| Method | MAE (m) | RMSE (m) | R² |
|---|---:|---:|---:|
| Current gap repeated | 1.574 | 9.078 | 0.9302 |
| Centralized DNN | 1.925 | 9.072 | 0.9303 |
| FedAvg | 3.084 | 9.766 | 0.9193 |
| Masked FedAvg | 3.072 | 9.683 | 0.9206 |

The trained benchmarks predate the split-boundary correction. The 174,939 test rows were unchanged. Persistence had the lowest MAE. See [aggregate results](results/final_analysis/master_results.csv) and the [five-round FedAvg trace](results/analysis/federated_convergence.csv).

## Data and training

Private recordings, row-level predictions and client partitions are excluded. Training and dataset validation require authorized access to the original I-24 data. Place the 33 source CSVs under data/raw/I24/version_1.1.1/I24_processed_v2/. With the environment activated, run:

    python -m src.data_pipeline.preprocess_i24
    python -m src.data_pipeline.validate_acc_dataset
    python -m src.modeling.create_vehicle_clients --clients 10
    python -m pytest -q

The dashboard uses a standalone training runner. Flower entry points are in src/federated. The network and cloud modules simulate link conditions. Rebuilding historical summaries requires the original experiment artifacts.

## Scope

The ten clients represent partitions of recordings from one instrumented vehicle. The model forecasts distance only. No physical vehicle control or cloud deployment was evaluated. The masking prototype demonstrates numerical cancellation. The noise experiments do not establish a formal privacy budget.

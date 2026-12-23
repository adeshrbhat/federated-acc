from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FED = PROJECT_ROOT / "results" / "federated"
CENT = PROJECT_ROOT / "results" / "centralized"
OUT = PROJECT_ROOT / "results" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

fed = pd.read_csv(FED / "round_metrics.csv")
with open(FED / "final_metrics.json", encoding="utf-8") as f:
    meta = json.load(f)
with open(CENT / "metrics.json", encoding="utf-8") as f:
    cent = json.load(f)

def metric(d, key):
    if key in d: return float(d[key])
    for k in ("metrics", "test", "final"):
        if isinstance(d.get(k), dict) and key in d[k]:
            return float(d[k][key])
    raise KeyError(f"Missing {key} in centralized metrics.json")

c_mae, c_rmse, c_r2 = metric(cent,"mae"), metric(cent,"rmse"), metric(cent,"r2")
last = fed.iloc[-1]
f_mae, f_rmse, f_r2 = map(float, (last["mae"], last["rmse"], last["r2"]))

fed.to_csv(OUT / "federated_convergence.csv", index=False)
pd.DataFrame([
    ["Centralized ACC DNN", c_mae, c_rmse, c_r2],
    [f"Federated ACC DNN (FedAvg, Round {int(last['round'])})", f_mae, f_rmse, f_r2],
], columns=["model","mae","rmse","r2"]).to_csv(OUT / "centralized_vs_federated.csv", index=False)

summary = {
    "experiment": meta.get("experiment"),
    "num_clients": meta.get("num_clients"),
    "num_rounds": meta.get("num_rounds"),
    "test_samples": int(last["num-examples"]),
    "features": meta.get("features"),
    "target": meta.get("target"),
    "final_federated": {"round": int(last["round"]), "mae": f_mae, "rmse": f_rmse, "r2": f_r2},
    "centralized_baseline": {"mae": c_mae, "rmse": c_rmse, "r2": c_r2},
    "comparison": {
        "mae_gap_percent": (f_mae-c_mae)/c_mae*100,
        "rmse_gap_percent": (f_rmse-c_rmse)/c_rmse*100,
        "r2_retention_percent": f_r2/c_r2*100,
    }
}
with open(OUT / "analysis_summary.json","w",encoding="utf-8") as f:
    json.dump(summary,f,indent=2)

plots = [
    ("mae","MAE","Federated ACC DNN Convergence - MAE","mae_convergence.png"),
    ("rmse","RMSE","Federated ACC DNN Convergence - RMSE","rmse_convergence.png"),
    ("r2","R²","Federated ACC DNN Convergence - R²","r2_convergence.png"),
]
for col,y,title,name in plots:
    plt.figure(figsize=(8,5))
    plt.plot(fed["round"],fed[col],marker="o")
    plt.xlabel("Communication Round"); plt.ylabel(y); plt.title(title)
    plt.grid(True,alpha=.3); plt.tight_layout(); plt.savefig(OUT/name,dpi=200); plt.close()

plt.figure(figsize=(8,5))
x=range(3)
plt.plot(list(x),[c_mae,c_rmse,c_r2],marker="o",label="Centralized")
plt.plot(list(x),[f_mae,f_rmse,f_r2],marker="o",label="Federated Round 5")
plt.xticks(list(x),["MAE","RMSE","R²"]); plt.ylabel("Metric value")
plt.title("Centralized vs Federated ACC DNN"); plt.legend()
plt.grid(True,alpha=.3); plt.tight_layout()
plt.savefig(OUT/"model_comparison.png",dpi=200); plt.close()

print("="*60)
print("FEDERATED RESULTS ANALYSIS COMPLETED")
print("="*60)
print(f"Final Federated: MAE={f_mae:.6f}, RMSE={f_rmse:.6f}, R2={f_r2:.6f}")
print(f"Centralized:     MAE={c_mae:.6f}, RMSE={c_rmse:.6f}, R2={c_r2:.6f}")
print(f"R2 retention: {f_r2/c_r2*100:.2f}%")
print(f"Output: {OUT}")

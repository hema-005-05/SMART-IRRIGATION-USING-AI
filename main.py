"""Command-line pipeline: load data -> Kalman, HMM, DBN -> compare -> save graphs + CSVs."""
import os
import matplotlib.pyplot as plt
import pandas as pd

from generate_dataset import generate
from src.pipeline import Params, run_pipeline
from src import visualization as viz

DATA = "data/irrigation_dataset.csv"
os.makedirs("outputs", exist_ok=True)

if not os.path.exists(DATA):
    print("Dataset not found - generating it...")
    os.makedirs("data", exist_ok=True)
    generate().to_csv(DATA, index=False)

df = pd.read_csv(DATA, parse_dates=["timestamp"])
print("Dataset:", df.shape)
p = Params()
out = run_pipeline(df, p)
res, preds, test = out["results"], out["predictions"], out["test"]

print("\nHMM states:", out["hmm"].state_table())
print("\n=========== MODEL COMPARISON ===========")
print(res.to_string(index=False))
best = res[res["Algorithm"] != "Raw Sensor (baseline)"].sort_values("RMSE (%)").iloc[0]["Algorithm"]
print("\nLowest RMSE:", best)

res.to_csv("outputs/model_comparison.csv", index=False)
preds.to_csv("outputs/predictions.csv", index=False)

series = {"Raw Sensor": test["soil_moisture_measured"], "Kalman Filter": preds["kalman_estimate"],
          "HMM": preds["hmm_estimate"], "DBN": preds["dbn_estimate"]}
viz.plot_dataset(df).savefig("outputs/01_dataset_overview.png", dpi=120)
viz.plot_estimates(test, {"Raw Sensor": series["Raw Sensor"], "Kalman Filter": series["Kalman Filter"]},
                   title="Kalman Filter vs raw sensor").savefig("outputs/02_kalman.png", dpi=120)
viz.plot_hmm_states(preds).savefig("outputs/03_hmm_states.png", dpi=120)
viz.plot_irrigation(preds, p.dry_threshold).savefig("outputs/04_dbn_irrigation.png", dpi=120)
viz.plot_estimates(test, series, title="All algorithms vs reference").savefig("outputs/05_comparison.png", dpi=120)
viz.plot_error_bars(res).savefig("outputs/06_error_bars.png", dpi=120)
plt.close("all")
print("\nSaved CSVs and graphs in the outputs/ folder.")

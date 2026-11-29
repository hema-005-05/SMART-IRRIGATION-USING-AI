import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"Reference": "black", "Raw Sensor": "#bbbbbb", "Kalman": "#1f77b4",
          "HMM": "#ff7f0e", "DBN": "#2ca02c"}


def plot_dataset(df, n=3000):
    d = df.iloc[:n]
    fig, ax = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(d["soil_moisture_measured"], color="#bbb", label="Measured")
    ax[0].plot(d["soil_moisture_reference"], color="k", label="Reference")
    ax[0].set_ylabel("Moisture %"); ax[0].legend(loc="upper right")
    ax[1].plot(d["air_temperature"], color="tab:red"); ax[1].set_ylabel("Temp °C")
    ax[2].plot(d["humidity"], color="tab:blue"); ax[2].set_ylabel("Humidity %")
    ax[3].bar(d.index, d["rainfall"], color="tab:cyan", width=1)
    ax[3].plot(d["irrigation"] * d["rainfall"].max(), color="tab:green", alpha=.5, label="Irrigation ON")
    ax[3].set_ylabel("Rain mm"); ax[3].legend(loc="upper right")
    fig.tight_layout(); return fig


def plot_estimates(test, series, window=(0, 1500), title="Soil moisture estimation"):
    a, b = window
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(test["soil_moisture_reference"].iloc[a:b].to_numpy(), "k", lw=2, label="Reference")
    for name, y in series.items():
        ax.plot(np.asarray(y)[a:b], label=name, color=COLORS.get(name.split()[0]), alpha=.9)
    ax.set_xlabel("Test time step"); ax.set_ylabel("Soil moisture (%)")
    ax.set_title(title); ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); return fig


def plot_irrigation(preds, dry, window=(0, 1500)):
    a, b = window
    d = preds.iloc[a:b]
    fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    ax[0].plot(d["soil_moisture_reference"].to_numpy(), "k", label="Reference moisture")
    ax[0].axhline(dry, color="red", ls="--", label=f"Dry threshold ({dry}%)")
    ax[0].legend(); ax[0].set_ylabel("Moisture %")
    ax[1].plot(d["dbn_irrigation_probability"].to_numpy(), color="tab:green")
    ax[1].axhline(0.5, color="gray", ls="--"); ax[1].set_ylim(0, 1.05)
    ax[1].set_ylabel("P(irrigate)"); ax[1].set_xlabel("Test time step")
    fig.tight_layout(); return fig


def plot_hmm_states(preds, window=(0, 1500)):
    a, b = window
    d = preds.iloc[a:b]
    cmap = {"Dry": "#d62728", "Normal": "#2ca02c", "Wet": "#1f77b4"}
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(d["soil_moisture_reference"].to_numpy(), "k", lw=1)
    x = np.arange(len(d))
    for lab, col in cmap.items():
        m = (d["hmm_condition"] == lab).to_numpy()
        ax.scatter(x[m], d["soil_moisture_reference"].to_numpy()[m], s=6, color=col, label=lab)
    ax.set_ylabel("Moisture %"); ax.set_xlabel("Test time step")
    ax.set_title("HMM hidden condition"); ax.legend(); fig.tight_layout(); return fig


def plot_error_bars(results):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    names = results["Algorithm"].str.replace(" (baseline)", "", regex=False)
    ax[0].bar(names, results["RMSE (%)"], color=["#bbb", "#1f77b4", "#ff7f0e", "#2ca02c"])
    ax[0].set_title("RMSE (lower is better)"); ax[0].tick_params(axis="x", rotation=20)
    ax[1].bar(names, results["F1"], color=["#bbb", "#1f77b4", "#ff7f0e", "#2ca02c"])
    ax[1].set_title("Irrigation decision F1 (higher is better)"); ax[1].set_ylim(0, 1)
    ax[1].tick_params(axis="x", rotation=20)
    fig.tight_layout(); return fig

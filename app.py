"""Streamlit interface:  streamlit run app.py"""
import io
import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from generate_dataset import generate
from src.pipeline import REQUIRED, Params, run_pipeline
from src import visualization as viz

st.set_page_config(page_title="Smart Irrigation AI", page_icon="🌱", layout="wide")
st.title("🌱 Smart Irrigation System using AI")
st.caption("Kalman Filter · Hidden Markov Model · Dynamic Bayesian Network — one dataset, three algorithms")

DATA = "data/irrigation_dataset.csv"


@st.cache_data(show_spinner=False)
def load_default():
    if not os.path.exists(DATA):
        os.makedirs("data", exist_ok=True)
        generate().to_csv(DATA, index=False)
    return pd.read_csv(DATA, parse_dates=["timestamp"])


# ---------------- Sidebar ----------------
st.sidebar.header("1. Dataset")
upload = st.sidebar.file_uploader("Upload your own CSV (optional)", type="csv")
if st.sidebar.button("Generate a NEW simulated dataset"):
    n = 50000
    generate(n=n, seed=int(pd.Timestamp.now().timestamp()) % 100000).to_csv(DATA, index=False)
    load_default.clear()
if upload is not None:
    df = pd.read_csv(upload)
else:
    df = load_default()
st.sidebar.write(f"Rows: **{len(df):,}**")
with st.sidebar.expander("Required columns"):
    st.code("\n".join(REQUIRED))

st.sidebar.header("2. Settings")
train_pct = st.sidebar.slider("Training data (%)", 50, 90, 80, 5)
dry = st.sidebar.slider("Dry threshold (%)", 15.0, 40.0, 30.0, 0.5)
wet = st.sidebar.slider("Wet threshold (%)", 35.0, 55.0, 40.0, 0.5)
hmm_states = st.sidebar.slider("HMM hidden states", 3, 8, 5)
dbn_bins = st.sidebar.slider("DBN moisture bins", 8, 40, 24)
q_scale = st.sidebar.slider("Kalman process-noise scale", 0.1, 10.0, 1.0, 0.1)
r_scale = st.sidebar.slider("Kalman measurement-noise scale", 0.1, 10.0, 1.0, 0.1)
run = st.sidebar.button("▶ Train & evaluate", type="primary")

if run or "out" not in st.session_state:
    with st.spinner("Training Kalman, HMM and DBN..."):
        try:
            st.session_state["out"] = run_pipeline(
                df, Params(train_pct / 100, dry, wet, hmm_states, dbn_bins, q_scale, r_scale))
        except Exception as e:
            st.error(f"Could not run: {e}")
            st.stop()

out = st.session_state["out"]
p, res, preds, test = out["params"], out["results"], out["predictions"], out["test"]
window = st.sidebar.slider("Graph window (test steps)", 200, min(5000, len(test)), 1500, 100)
win = (0, window)

tabs = st.tabs(["📊 Dataset", "📈 Kalman", "🔷 HMM", "🕸 DBN", "🏆 Comparison", "💧 Irrigation Advisor"])

with tabs[0]:
    st.dataframe(df.head(200), width="stretch")
    st.write(df.select_dtypes("number").describe().round(2))
    st.pyplot(viz.plot_dataset(out["train"]))

with tabs[1]:
    k = out["kalman"]
    c = st.columns(2)
    c[0].metric("Learned process noise Q", f"{k.Q:.4f}")
    c[1].metric("Learned measurement noise R", f"{k.R:.4f}")
    st.pyplot(viz.plot_estimates(test, {"Raw Sensor": test["soil_moisture_measured"],
                                        "Kalman Filter": preds["kalman_estimate"]}, win,
                                 "Kalman Filter vs raw sensor"))
    st.info("The Kalman filter blends a physical prediction (weather + irrigation effect) with the noisy sensor.")

with tabs[2]:
    st.write("Learned hidden states (mapped by their average moisture):")
    st.table(pd.DataFrame(out["hmm"].state_table(), columns=["State", "Mean moisture %", "Condition"]))
    st.pyplot(viz.plot_hmm_states(preds, win))

with tabs[3]:
    st.pyplot(viz.plot_irrigation(preds, p.dry_threshold, win))
    st.info("The DBN keeps a probability distribution over moisture bins and updates it each time step "
            "using irrigation, rain and daylight (transition) and the sensor reading (evidence).")

with tabs[4]:
    st.dataframe(res, width="stretch")
    best = res[res["Algorithm"] != "Raw Sensor (baseline)"].sort_values("RMSE (%)").iloc[0]["Algorithm"]
    st.success(f"Lowest RMSE: **{best}**")
    st.pyplot(viz.plot_estimates(test, {"Raw Sensor": test["soil_moisture_measured"],
                                        "Kalman Filter": preds["kalman_estimate"],
                                        "HMM": preds["hmm_estimate"], "DBN": preds["dbn_estimate"]},
                                 win, "All algorithms vs reference"))
    st.pyplot(viz.plot_error_bars(res))
    c = st.columns(2)
    c[0].download_button("⬇ model_comparison.csv", res.to_csv(index=False), "model_comparison.csv")
    c[1].download_button("⬇ predictions.csv", preds.to_csv(index=False), "predictions.csv")

with tabs[5]:
    st.subheader("Should I irrigate right now?")
    a, b = st.columns(2)
    moist = a.number_input("Sensor soil moisture (%)", 0.0, 100.0, 27.0)
    temp = b.number_input("Air temperature (°C)", -10.0, 55.0, 30.0)
    hum = a.number_input("Humidity (%)", 0.0, 100.0, 50.0)
    rain = b.number_input("Rainfall (mm)", 0.0, 50.0, 0.0)
    solar = a.number_input("Solar radiation (W/m²)", 0.0, 1200.0, 600.0)
    valve = b.selectbox("Irrigation valve currently", ["OFF", "ON"])
    if st.button("Get advice"):
        est, pdry = out["dbn"].single(moist)
        row = pd.DataFrame([{"soil_moisture_measured": moist, "air_temperature": temp,
                             "humidity": hum, "rainfall": rain, "solar_radiation": solar,
                             "irrigation": int(valve == "ON")}])
        _, _, cond = out["hmm"].predict(row)
        c = st.columns(3)
        c[0].metric("DBN moisture estimate", f"{est:.1f}%")
        c[1].metric("P(soil is dry)", f"{pdry*100:.0f}%")
        c[2].metric("HMM condition", str(cond[0]))
        if rain > 1.0:
            st.info("🌧 Rain detected - skip irrigation.")
        elif pdry > 0.5:
            st.error("💧 IRRIGATION NEEDED")
        else:
            st.success("✅ No irrigation needed")
        st.caption("Single-reading advice has no history; for best accuracy use the full time-series (DBN tab).")

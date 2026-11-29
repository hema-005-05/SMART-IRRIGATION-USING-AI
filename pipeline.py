from dataclasses import dataclass

import numpy as np
import pandas as pd

from .dbn_model import DBNModel
from .evaluation import evaluate
from .hmm_model import HMMModel
from .kalman_filter import KalmanFilterModel

REQUIRED = ["air_temperature", "humidity", "rainfall", "solar_radiation", "irrigation",
            "soil_moisture_measured", "soil_moisture_reference"]


@dataclass
class Params:
    train_frac: float = 0.8
    dry_threshold: float = 30.0
    wet_threshold: float = 40.0
    hmm_states: int = 5
    dbn_bins: int = 24
    q_scale: float = 1.0
    r_scale: float = 1.0


def validate(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    return df.dropna(subset=REQUIRED).reset_index(drop=True)


def run_pipeline(df, p=None):
    p = p or Params()
    df = validate(df)
    split = int(len(df) * p.train_frac)
    train, test = df.iloc[:split].copy(), df.iloc[split:].copy().reset_index(drop=True)

    kf = KalmanFilterModel(p.q_scale, p.r_scale).fit(train)
    kalman_all = kf.filter(df)
    kalman_test = kalman_all[split:]

    hmm = HMMModel(p.hmm_states, p.dry_threshold, p.wet_threshold).fit(train)
    hmm_est, hmm_states, hmm_labels = hmm.predict(test)

    dbn = DBNModel(p.dbn_bins, p.dry_threshold).fit(train)
    dbn_est, dbn_pdry = dbn.filter(test)

    actual = test["soil_moisture_reference"].to_numpy()
    estimates = {
        "Raw Sensor (baseline)": test["soil_moisture_measured"].to_numpy(),
        "Kalman Filter": kalman_test,
        "HMM": hmm_est,
        "DBN": dbn_est,
    }
    results = evaluate(actual, estimates, p.dry_threshold, p.wet_threshold)

    preds = test.copy()
    preds["kalman_estimate"] = kalman_test
    preds["hmm_state"] = hmm_states
    preds["hmm_condition"] = hmm_labels
    preds["hmm_estimate"] = hmm_est
    preds["dbn_estimate"] = dbn_est
    preds["dbn_irrigation_probability"] = dbn_pdry
    preds["irrigation_needed_dbn"] = (dbn_pdry > 0.5).astype(int)

    return dict(results=results, predictions=preds, train=train, test=test,
                kalman=kf, hmm=hmm, dbn=dbn, params=p)

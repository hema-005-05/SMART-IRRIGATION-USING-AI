"""Generate a large, realistic simulated irrigation dataset (50,000 rows, 15-min interval)."""
import numpy as np
import pandas as pd


def generate(n=50000, seed=42, freq_min=15):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01", periods=n, freq=f"{freq_min}min")
    hour = ts.hour.values + ts.minute.values / 60
    doy = ts.dayofyear.values
    seasonal = np.sin(2 * np.pi * (doy - 80) / 365)

    # Air temperature (seasonal + daily cycle + slow noise)
    slow = np.zeros(n)
    for i in range(1, n):
        slow[i] = 0.98 * slow[i - 1] + rng.normal(0, 0.15)
    temp = 24 + 6 * seasonal + 5 * np.sin(2 * np.pi * (hour - 9) / 24) + slow

    # Rainfall (mm per step) - random rain events
    rain = np.zeros(n)
    remaining, intensity = 0, 0.0
    for i in range(n):
        if remaining == 0 and rng.random() < 0.003:
            remaining = rng.geometric(1 / 8)
            intensity = rng.uniform(0.2, 0.9)
        if remaining > 0:
            rain[i] = rng.exponential(intensity)
            remaining -= 1

    # Solar radiation (W/m2) and humidity (%)
    cloud = np.clip(0.85 + rng.normal(0, 0.1, n), 0.3, 1.0)
    cloud = np.where(rain > 0, 0.4, cloud)
    solar = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None) * (750 + 150 * seasonal) * cloud
    hum_noise = np.zeros(n)
    for i in range(1, n):
        hum_noise[i] = 0.95 * hum_noise[i - 1] + rng.normal(0, 1.0)
    humidity = np.clip(65 - 2.2 * (temp - 24) + 12 * (rain > 0) + hum_noise, 25, 98)

    # Soil moisture (% volumetric water content) + irrigation controller
    m = np.zeros(n)
    m[0] = 35.0
    irr = np.zeros(n, dtype=int)
    valve, start_thr, stop_thr = 0, 27.0, 38.0
    for i in range(1, n):
        if valve == 0 and m[i - 1] < start_thr and rain[i] < 0.2 and rng.random() < 0.15:
            valve = 1
            stop_thr = rng.normal(38, 2)
        elif valve == 1 and m[i - 1] > stop_thr:
            valve = 0
            start_thr = rng.normal(26, 3)
        irr[i] = valve
        et = 0.00016 * solar[i] * (1 + 0.03 * (temp[i] - 24)) * (1 + (70 - humidity[i]) / 150)
        drain = 0.004 * max(m[i - 1] - 30, 0)
        gain = 0.35 * valve + 1.1 * rain[i]
        m[i] = np.clip(m[i - 1] - et - drain + gain + rng.normal(0, 0.04), 5, 60)

    # Noisy sensor with occasional spikes
    measured = m + rng.normal(0, 1.2, n)
    spikes = rng.random(n) < 0.003
    measured[spikes] += rng.choice([-1, 1], spikes.sum()) * rng.uniform(5, 10, spikes.sum())
    measured = np.clip(measured, 0, 100)

    return pd.DataFrame({
        "timestamp": ts,
        "air_temperature": temp.round(3),
        "humidity": humidity.round(3),
        "rainfall": rain.round(3),
        "solar_radiation": solar.round(2),
        "irrigation": irr,
        "soil_moisture_reference": m.round(3),
        "soil_moisture_measured": measured.round(3),
    })


if __name__ == "__main__":
    df = generate()
    df.to_csv("data/irrigation_dataset.csv", index=False)
    print("Saved data/irrigation_dataset.csv", df.shape)
    print(df.describe().round(2).T[["mean", "min", "max"]])

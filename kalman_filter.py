import numpy as np

CONTROL_FEATURES = ["solar_radiation", "air_temperature", "humidity", "rainfall", "irrigation"]


class KalmanFilterModel:
    """1-D Kalman filter for soil moisture with a learned control input.

    State:      x_t = x_(t-1) + B . u_t + w      (w ~ N(0, Q))
    Measure:    z_t = x_t + v                    (v ~ N(0, R))
    u_t = solar radiation, temperature, humidity, rainfall, irrigation.
    B, Q and R are learned from the TRAINING data only.
    """

    def __init__(self, q_scale=1.0, r_scale=1.0):
        self.q_scale, self.r_scale = q_scale, r_scale

    def fit(self, train):
        z = train["soil_moisture_measured"].to_numpy()
        ref = train["soil_moisture_reference"].to_numpy()
        X = np.column_stack([train[CONTROL_FEATURES].to_numpy(), np.ones(len(train))])[1:]
        dz = np.diff(z)
        self.beta, *_ = np.linalg.lstsq(X, dz, rcond=None)
        noise_var = max(np.var(z - ref), 1e-3)
        resid_var = np.var(dz - X @ self.beta)
        self.R = noise_var * self.r_scale
        self.Q = max(resid_var - 2 * noise_var, 1e-4) * self.q_scale
        return self

    def filter(self, df):
        z = df["soil_moisture_measured"].to_numpy()
        U = np.column_stack([df[CONTROL_FEATURES].to_numpy(), np.ones(len(df))])
        est = np.zeros(len(df))
        x, P = z[0], self.R
        est[0] = x
        for t in range(1, len(df)):
            x = x + U[t] @ self.beta          # predict
            P = P + self.Q
            K = P / (P + self.R)              # Kalman gain
            x = x + K * (z[t] - x)            # update
            P = (1 - K) * P
            est[t] = x
        return np.clip(est, 0, 100)

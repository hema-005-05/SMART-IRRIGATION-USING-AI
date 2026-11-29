import numpy as np

FEATURES = ["soil_moisture_measured"]


class GaussianHMM1D:
    """Small pure-NumPy Gaussian HMM (Baum-Welch training + Viterbi decoding)."""

    def __init__(self, n_states, n_iter=40, tol=1e-4):
        self.n, self.n_iter, self.tol = n_states, n_iter, tol

    def _emission(self, x):
        v = self.var[None, :]
        b = np.exp(-0.5 * (x[:, None] - self.mean[None, :]) ** 2 / v) / np.sqrt(2 * np.pi * v)
        return np.maximum(b, 1e-300)

    def fit(self, x, init_means):
        n, T = self.n, len(x)
        self.mean = np.asarray(init_means, dtype=float).copy()
        self.var = np.full(n, x.var() / n + 1e-3)
        self.pi = np.full(n, 1.0 / n)
        self.A = np.full((n, n), 0.1 / max(n - 1, 1))
        np.fill_diagonal(self.A, 0.9)
        prev = -np.inf
        for _ in range(self.n_iter):
            B = self._emission(x)
            alpha, c = np.zeros((T, n)), np.zeros(T)
            a = self.pi * B[0]; c[0] = a.sum(); alpha[0] = a / c[0]
            for t in range(1, T):
                a = (alpha[t - 1] @ self.A) * B[t]
                c[t] = a.sum(); alpha[t] = a / c[t]
            beta = np.ones((T, n))
            for t in range(T - 2, -1, -1):
                beta[t] = (self.A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
            gamma = alpha * beta
            gamma /= gamma.sum(1, keepdims=True)
            xi = np.zeros((n, n))
            for t in range(T - 1):
                xi += alpha[t][:, None] * self.A * (B[t + 1] * beta[t + 1])[None, :] / c[t + 1]
            self.pi = gamma[0]
            self.A = xi / np.maximum(xi.sum(1, keepdims=True), 1e-12)
            w = gamma.sum(0) + 1e-12
            self.mean = (gamma * x[:, None]).sum(0) / w
            self.var = np.maximum((gamma * (x[:, None] - self.mean) ** 2).sum(0) / w, 1e-3)
            ll = np.log(c).sum()
            if abs(ll - prev) < self.tol * abs(ll):
                break
            prev = ll
        return self

    def predict(self, x):
        T, n = len(x), self.n
        logB = np.log(self._emission(x))
        logA = np.log(self.A + 1e-300)
        delta = np.log(self.pi + 1e-300) + logB[0]
        back = np.zeros((T, n), dtype=int)
        for t in range(1, T):
            s = delta[:, None] + logA
            back[t] = s.argmax(0)
            delta = s.max(0) + logB[t]
        path = np.zeros(T, dtype=int)
        path[-1] = delta.argmax()
        for t in range(T - 2, -1, -1):
            path[t] = back[t + 1, path[t + 1]]
        return path


class HMMModel:
    """Gaussian HMM whose hidden states are interpreted as Dry / Normal / Wet."""

    def __init__(self, n_states=3, dry=30.0, wet=40.0):
        self.n_states, self.dry, self.wet = n_states, dry, wet

    def _x(self, df):
        return df["soil_moisture_measured"].to_numpy(dtype=float)

    def fit(self, train):
        x = self._x(train)
        qs = np.quantile(x, np.linspace(0.1, 0.9, self.n_states))
        self.model = GaussianHMM1D(self.n_states).fit(x, qs)
        states = self.model.predict(x)
        ref = train["soil_moisture_reference"].to_numpy()
        self.state_means = np.array([
            ref[states == s].mean() if np.any(states == s) else ref.mean()
            for s in range(self.n_states)])
        return self

    def label(self, mean_moisture):
        return np.where(mean_moisture < self.dry, "Dry",
                        np.where(mean_moisture > self.wet, "Wet", "Normal"))

    def predict(self, df):
        states = self.model.predict(self._x(df))
        est = self.state_means[states]
        return est, states, self.label(est)

    def state_table(self):
        return [(s, round(float(m), 2), str(self.label(np.array([m]))[0]))
                for s, m in enumerate(self.state_means)]

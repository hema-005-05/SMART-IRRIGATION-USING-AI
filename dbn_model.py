import numpy as np


class DBNModel:
    """Discrete Dynamic Bayesian Network (2-slice) for soil moisture.

    Hidden state S_t  = soil-moisture bin.
    Observation O_t   = measured-moisture bin       P(O_t | S_t)
    Transition        P(S_t | S_(t-1), irrigation_t, rain_t, daytime_t)
    Inference: forward filtering (belief propagation through time).
    """

    def __init__(self, n_bins=24, dry=30.0, lo=5.0, hi=60.0, alpha=0.05):
        self.n, self.dry, self.alpha = n_bins, dry, alpha
        self.edges = np.linspace(lo, hi, n_bins + 1)

    def _bin(self, x):
        return np.clip(np.digitize(x, self.edges[1:-1]), 0, self.n - 1)

    @staticmethod
    def _ctx(df):
        return (df["irrigation"].to_numpy().astype(int) * 4
                + (df["rainfall"].to_numpy() > 0.05).astype(int) * 2
                + (df["solar_radiation"].to_numpy() > 150).astype(int))

    def fit(self, train):
        s = self._bin(train["soil_moisture_reference"].to_numpy())
        o = self._bin(train["soil_moisture_measured"].to_numpy())
        c = self._ctx(train)
        trans = np.full((8, self.n, self.n), self.alpha)
        np.add.at(trans, (c[1:], s[:-1], s[1:]), 1)
        self.trans = trans / trans.sum(axis=2, keepdims=True)
        emis = np.full((self.n, self.n), self.alpha)
        np.add.at(emis, (s, o), 1)
        self.emis = emis / emis.sum(axis=1, keepdims=True)
        prior = np.bincount(s, minlength=self.n) + self.alpha
        self.prior = prior / prior.sum()
        ref = train["soil_moisture_reference"].to_numpy()
        centers = (self.edges[:-1] + self.edges[1:]) / 2
        self.bin_means = np.array([ref[s == k].mean() if np.any(s == k) else centers[k]
                                   for k in range(self.n)])
        self.dry_bins = self.bin_means < self.dry
        return self

    def filter(self, df):
        o = self._bin(df["soil_moisture_measured"].to_numpy())
        c = self._ctx(df)
        est, pdry = np.zeros(len(df)), np.zeros(len(df))
        belief = self.prior * self.emis[:, o[0]]
        belief /= belief.sum()
        for t in range(len(df)):
            if t > 0:
                belief = (belief @ self.trans[c[t]]) * self.emis[:, o[t]]
                belief /= belief.sum()
            est[t] = belief @ self.bin_means
            pdry[t] = belief[self.dry_bins].sum()
        return est, pdry

    def single(self, measured):
        """Irrigation probability from ONE reading (no history)."""
        b = self.prior * self.emis[:, self._bin(np.array([measured]))[0]]
        b /= b.sum()
        return float(b @ self.bin_means), float(b[self.dry_bins].sum())

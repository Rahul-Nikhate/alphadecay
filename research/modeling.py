"""Models, metrics and inference."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config


class Standardizer:
    """Winsorise at training 0.5/99.5 percentiles, then z-score. Fitted on training rows only."""

    def fit(self, X: pd.DataFrame):
        self.cols = list(X.columns)
        self.lo = X.quantile(0.005).values
        self.hi = X.quantile(0.995).values
        Z = np.clip(X.values, self.lo, self.hi)
        self.mu = Z.mean(0)
        self.sd = Z.std(0) + 1e-12
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Z = np.clip(X[self.cols].values.astype(np.float64), self.lo, self.hi)
        return (Z - self.mu) / self.sd


def winsorize_target(y: np.ndarray, q=0.001):
    lo, hi = np.quantile(y, [q, 1 - q])
    return np.clip(y, lo, hi)


class Ridge:
    """Closed-form ridge on standardised features with an unpenalised intercept."""

    def __init__(self, features, alpha=1.0):
        self.features = list(features)
        self.alpha = alpha

    def fit(self, df: pd.DataFrame, ycol: str):
        self.std = Standardizer().fit(df[self.features])
        X = self.std.transform(df)
        y = winsorize_target(df[ycol].values.astype(np.float64))
        self.b0 = y.mean()
        Xc = X - X.mean(0)
        A = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
        self.beta = np.linalg.solve(A, Xc.T @ (y - self.b0))
        self.b0 = self.b0 - X.mean(0) @ self.beta
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.std.transform(df) @ self.beta + self.b0

    def coef_table(self):
        return dict(zip(self.features, np.round(self.beta, 4).tolist()))


class GBT:
    """Gradient-boosted trees (scikit-learn HistGradientBoosting): the nonlinearity check."""

    def __init__(self, features, max_rows=600_000, seed=0):
        self.features = list(features)
        self.max_rows = max_rows
        self.seed = seed

    def fit(self, df: pd.DataFrame, ycol: str):
        d = df.sample(n=min(self.max_rows, len(df)), random_state=self.seed)
        y = winsorize_target(d[ycol].values.astype(np.float64))
        self.m = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=500,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, random_state=self.seed,
        )
        self.m.fit(d[self.features].values, y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.m.predict(df[self.features].values)


# ---------- metrics ----------

def ic(pred, y) -> float:
    return float(spearmanr(pred, y).statistic)


def r2_oos(pred, y) -> float:
    """Out-of-sample R^2 against a zero forecast (the natural benchmark for short-horizon returns)."""
    return float(1 - np.sum((y - pred) ** 2) / np.sum(y**2))


def hit_rate(pred, y) -> float:
    m = y != 0
    return float(np.mean(np.sign(pred[m]) == np.sign(y[m])))


def per_stockday(df: pd.DataFrame, pred: np.ndarray, ycol: str) -> pd.DataFrame:
    d = pd.DataFrame({"day": df.day.values, "sym": df.sym.values, "p": pred, "y": df[ycol].values})
    rows = []
    for (day, sym), g in d.groupby(["day", "sym"], sort=False):
        rows.append({"day": day, "sym": sym, "n": len(g), "ic": ic(g.p, g.y),
                     "r2": r2_oos(g.p.values, g.y.values), "hit": hit_rate(g.p.values, g.y.values)})
    return pd.DataFrame(rows)


def bootstrap_mean_ci(x, n_boot=5000, seed=0, level=0.95):
    """Percentile CI of the mean by resampling stock-days (clusters) with replacement."""
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def summarize(psd: pd.DataFrame) -> dict:
    m, lo, hi = bootstrap_mean_ci(psd.ic.values)
    return {"ic": round(m, 4), "ic_ci95": [round(lo, 4), round(hi, 4)],
            "r2": round(float(psd.r2.mean()), 5), "hit": round(float(psd.hit.mean()), 4),
            "stock_days": int(len(psd)), "frac_stockdays_ic_pos": round(float((psd.ic > 0).mean()), 3)}


def hac_univariate(df: pd.DataFrame, feature: str, ycol: str, horizon_s: int) -> dict:
    """OLS of the target on one standardised feature with Newey-West (HAC) standard errors.

    Lags = number of grid steps the forward-return window overlaps.
    """
    x = df[feature].values.astype(np.float64)
    lo, hi = np.quantile(x, [0.005, 0.995])
    x = np.clip(x, lo, hi)
    x = (x - x.mean()) / (x.std() + 1e-12)
    y = winsorize_target(df[ycol].values.astype(np.float64))
    lags = int(round(horizon_s * 1e9 / config.GRID_NS))
    res = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"beta_bps_per_sd": round(float(res.params[1]), 4), "t_hac": round(float(res.tvalues[1]), 2),
            "t_ols": round(float(res.params[1] / np.sqrt(res.scale / np.sum((x - x.mean()) ** 2))), 2),
            "r2": round(float(res.rsquared), 5), "lags": lags}


def placebo_targets(df: pd.DataFrame, ycol: str, seed=0) -> np.ndarray:
    """Circularly shift each stock-day's target by a random offset of at least 10 minutes."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(df))
    min_shift = int(600e9 / config.GRID_NS)
    for idx in df.groupby(["day", "sym"], sort=False).indices.values():
        n = len(idx)
        s = int(rng.integers(min_shift, max(min_shift + 1, n - min_shift)))
        out[idx] = np.roll(df[ycol].values[idx], s)
    return out

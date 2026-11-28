"""As-of order-book features and forward-return targets.

All features at time t use only events with timestamp <= t. `tests/test_features.py` checks this by
perturbing every event after t and asserting the features at t do not change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def ofi_increments(bp, bs, ap, as_):
    """Cont, Kukanov & Stoikov (2014) order-flow imbalance per event.

    e_n = 1{b_n >= b_{n-1}} q^b_n - 1{b_n <= b_{n-1}} q^b_{n-1}
        - 1{a_n <= a_{n-1}} q^a_n + 1{a_n >= a_{n-1}} q^a_{n-1}
    Positive = net buying pressure at the touch. The first event contributes 0.
    """
    bp = bp.astype(np.int64)
    ap = ap.astype(np.int64)
    bs = bs.astype(np.float64)
    as_ = as_.astype(np.float64)
    e = np.zeros(len(bp))
    if len(bp) < 2:
        return e
    b0, b1 = bp[:-1], bp[1:]
    a0, a1 = ap[:-1], ap[1:]
    e[1:] = (
        (b1 >= b0) * bs[1:]
        - (b1 <= b0) * bs[:-1]
        - (a1 <= a0) * as_[1:]
        + (a1 >= a0) * as_[:-1]
    )
    return e


class StockDay:
    """Event arrays for one stock on one day, with cumulative sums for O(1) window queries."""

    def __init__(self, ev: np.ndarray):
        self.ts = ev["ts"].astype(np.int64)
        self.bp = ev["bid_px"].astype(np.int64)
        self.ap = ev["ask_px"].astype(np.int64)
        self.bs = ev["bid_sz"].astype(np.float64)
        self.as_ = ev["ask_sz"].astype(np.float64)
        self.bd = ev["bid_d25"].astype(np.float64)
        self.ad = ev["ask_d25"].astype(np.float64)
        self.trade = ev["trade_sz"].astype(np.float64)
        self.mid = (self.bp + self.ap) / 2.0  # ITCH price units (1e-4 $)
        z = np.zeros(1)
        self.c_ofi = np.concatenate([z, np.cumsum(ofi_increments(self.bp, self.bs, self.ap, self.as_))])
        self.c_tf = np.concatenate([z, np.cumsum(self.trade)])
        self.c_depth = np.concatenate([z, np.cumsum((self.bs + self.as_) / 2.0)])

    def k(self, t):
        """Number of events with ts <= t (as-of count). Index of the as-of event is k - 1."""
        return np.searchsorted(self.ts, t, side="right")

    def features(self, t: np.ndarray) -> pd.DataFrame:
        t = np.asarray(t, dtype=np.int64)
        k = self.k(t)
        if np.any(k < 1):
            raise ValueError("feature time before first event")
        i = k - 1
        out = {}
        bs, as_ = self.bs[i], self.as_[i]
        out["imb"] = (bs - as_) / (bs + as_)
        k_norm = self.k(t - config.DEPTH_NORM_WINDOW_S * 10**9)
        depth = (self.c_depth[k] - self.c_depth[k_norm]) / np.maximum(k - k_norm, 1)
        depth = np.maximum(depth, 1.0)
        for w in config.FLOW_WINDOWS_S:
            kw = self.k(t - w * 10**9)
            out[f"ofi_{w}s"] = (self.c_ofi[k] - self.c_ofi[kw]) / depth
            out[f"tf_{w}s"] = (self.c_tf[k] - self.c_tf[kw]) / depth
        out["spread"] = (self.ap[i] - self.bp[i]) / config.TICK
        bd, ad = self.bd[i], self.ad[i]
        tot = bd + ad
        out["dimb"] = np.where(tot > 0, (bd - ad) / np.where(tot > 0, tot, 1), 0.0)
        return pd.DataFrame(out)

    def mid_at(self, t):
        return self.mid[self.k(t) - 1]

    def fwd_return_bps(self, t, h_ns, delay_ns=0):
        """Mid return from t + delay to t + delay + h, in basis points."""
        m0 = self.mid_at(t + delay_ns)
        m1 = self.mid_at(t + delay_ns + h_ns)
        return 1e4 * (m1 - m0) / m0

    def grid_times(self):
        start = max(config.SESSION_START_NS, int(self.ts[0]))
        return np.arange(start, config.SESSION_END_NS, config.GRID_NS, dtype=np.int64)

    def decision_times(self):
        """Event times inside the session: one per unique timestamp (all events in that ns are known)."""
        m = (self.ts >= config.SESSION_START_NS) & (self.ts <= config.SESSION_END_NS)
        return np.unique(self.ts[m])


def grid_frame(sd: StockDay) -> pd.DataFrame:
    t = sd.grid_times()
    df = sd.features(t)
    df.insert(0, "t", t)
    for h in config.HORIZONS_S:
        df[f"y_{h}s"] = sd.fwd_return_bps(t, h * 10**9)
    df["mid"] = sd.mid_at(t) / 1e4
    return df
